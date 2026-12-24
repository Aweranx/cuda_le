#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cuda.h>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <thrust/device_vector.h>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;
using u8 = unsigned char;

// 内存中按行优先、3 通道交错排布: [R0, G0, B0, R1, G1, B1, ...]
struct ImageRGB {
  int width = 0;
  int height = 0;
  int channels = 3;
  std::vector<u8> data;
};

std::optional<ImageRGB> load_rgb_image(const fs::path &file_path) {
  int w = 0, h = 0, orig_channels = 0;
  u8 *raw = stbi_load(file_path.c_str(), &w, &h, &orig_channels, 3);
  if (!raw) {
    fprintf(stderr, "Failed to load image %s: %s\n", file_path.c_str(),
            stbi_failure_reason());
    return std::nullopt;
  }

  ImageRGB img;
  img.width = w;
  img.height = h;
  img.channels = 3;
  img.data.assign(raw, raw + static_cast<size_t>(w) * h * 3);
  stbi_image_free(raw);
  return img;
}

bool save_gray_image(const fs::path &file_path, int width, int height,
                     const std::vector<u8> &gray) {
  if (file_path.has_parent_path()) {
    fs::create_directories(file_path.parent_path());
  }
  return stbi_write_png(file_path.c_str(), width, height, 1, gray.data(),
                        width) != 0;
}

bool is_supported_image(const fs::path &p) {
  std::string ext = p.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp";
}

std::vector<fs::path> collect_image_paths(const fs::path &input_path) {
  std::vector<fs::path> files;
  if (!fs::exists(input_path)) {
    fprintf(stderr, "Path does not exist: %s\n", input_path.c_str());
    return files;
  }
  if (fs::is_regular_file(input_path)) {
    files.push_back(input_path);
    return files;
  }
  for (const auto &entry : fs::directory_iterator(input_path)) {
    if (entry.is_regular_file() && is_supported_image(entry.path())) {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

__host__ __device__ __forceinline__ u8 rgb_to_gray_u8(u8 r, u8 g, u8 b) {
  return static_cast<u8>(0.299f * r + 0.587f * g + 0.114f * b);
}

// 优化版 rgb2gray：
// 1. 1D 展平全图：消除非 4 倍数宽图像（如 butterfly 493x356）的行首未对齐退化
// 2. Shared Memory 协作合并搬运：每 Block 256 线程处理 1024 像素（3072B = 768 个 uchar4）
// 分解搬运和计算逻辑，使得搬运可以连续访存，计算的时候可以交叉从sharedmemory取
//    - Global -> Shared Memory：分 3 趟连续读 256 个 uchar4，消除 3 倍跨步（0 浪费）
//    - Shared Memory -> Register：按步长 3 读 uchar4，因 gcd(3, 32) = 1，天然 0 Bank Conflict
//    - Register -> Global：打包 1 个 uchar4 一次性合并写回
template <int BLOCK_THREADS = 256>
__global__ void rgb2gray_opt(const u8 *__restrict__ d_in,
                             u8 *__restrict__ d_out, int num_pixels) {
  constexpr int PIXELS_PER_BLOCK = BLOCK_THREADS * 4;
  __shared__ uchar4 smem[BLOCK_THREADS * 3]; // 256 * 3 * 4B = 3 KB

  const int tid = threadIdx.x;
  const int block_pixel_start = blockIdx.x * PIXELS_PER_BLOCK;

  // 快路径：整个 Block 的 1024 个像素全部在图像范围内（绝大多数 Block）
  if (block_pixel_start + PIXELS_PER_BLOCK <= num_pixels) {
    // 1. 协作连续合并搬运 Global -> Shared Memory（3 趟，每趟 256 个连续 uchar4）
    const uchar4 *block_in4 =
        reinterpret_cast<const uchar4 *>(d_in + static_cast<size_t>(block_pixel_start) * 3);
    smem[tid] = block_in4[tid];
    smem[tid + BLOCK_THREADS] = block_in4[tid + BLOCK_THREADS];
    smem[tid + BLOCK_THREADS * 2] = block_in4[tid + BLOCK_THREADS * 2];
    __syncthreads();

    // 2. 从 Shared Memory 取出本线程负责的 4 个像素（步长 3 与 32 个 Bank 互质，0 Bank Conflict）
    const uchar4 p0 = smem[tid * 3 + 0]; // {R0, G0, B0, R1}
    const uchar4 p1 = smem[tid * 3 + 1]; // {G1, B1, R2, G2}
    const uchar4 p2 = smem[tid * 3 + 2]; // {B2, R3, G3, B3}

    uchar4 out;
    out.x = rgb_to_gray_u8(p0.x, p0.y, p0.z);
    out.y = rgb_to_gray_u8(p0.w, p1.x, p1.y);
    out.z = rgb_to_gray_u8(p1.z, p1.w, p2.x);
    out.w = rgb_to_gray_u8(p2.y, p2.z, p2.w);

    // 3. 1 条 32-bit 指令合并写回 4 个灰度像素
    uchar4 *block_out4 =
        reinterpret_cast<uchar4 *>(d_out + block_pixel_start);
    block_out4[tid] = out;
    return;
  }

  // 尾巴 Block（全图最多仅最后 1 个 Block 进入）
  const int remain_pixels = num_pixels - block_pixel_start;
  const int full_vec4 = remain_pixels / 4; // 仍可用 uchar4 搬运的完整 4 像素组数
  const int vec4_loads = full_vec4 * 3;
  const uchar4 *block_in4 =
      reinterpret_cast<const uchar4 *>(d_in + static_cast<size_t>(block_pixel_start) * 3);

  for (int idx = tid; idx < vec4_loads; idx += BLOCK_THREADS) {
    smem[idx] = block_in4[idx];
  }
  __syncthreads();

  if (tid < full_vec4) {
    const uchar4 p0 = smem[tid * 3 + 0];
    const uchar4 p1 = smem[tid * 3 + 1];
    const uchar4 p2 = smem[tid * 3 + 2];

    uchar4 out;
    out.x = rgb_to_gray_u8(p0.x, p0.y, p0.z);
    out.y = rgb_to_gray_u8(p0.w, p1.x, p1.y);
    out.z = rgb_to_gray_u8(p1.z, p1.w, p2.x);
    out.w = rgb_to_gray_u8(p2.y, p2.z, p2.w);

    uchar4 *block_out4 =
        reinterpret_cast<uchar4 *>(d_out + block_pixel_start);
    block_out4[tid] = out;
  }

  // 最后不足 4 个像素的零头（最多 3 个像素）
  const int tail_start = block_pixel_start + full_vec4 * 4;
  if (tail_start + tid < num_pixels) {
    const int p = tail_start + tid;
    const size_t r_idx = static_cast<size_t>(p) * 3;
    d_out[p] = rgb_to_gray_u8(d_in[r_idx], d_in[r_idx + 1], d_in[r_idx + 2]);
  }
}

bool verify_cpu(const ImageRGB &img, const std::vector<u8> &gpu_gray) {
  const int num_pixels = img.width * img.height;
  for (int i = 0; i < num_pixels; ++i) {
    u8 ref = rgb_to_gray_u8(img.data[i * 3], img.data[i * 3 + 1],
                            img.data[i * 3 + 2]);
    // 允许浮点舍入 ±1 的微小差异（GPU FMA vs CPU 非融合乘加）
    if (std::abs(static_cast<int>(gpu_gray[i]) - static_cast<int>(ref)) > 1) {
      fprintf(stderr, "Mismatch at pixel %d: gpu=%u, cpu=%u\n", i, gpu_gray[i],
              ref);
      return false;
    }
  }
  return true;
}

int main(int argc, char **argv) {
  std::string_view default_path = "asset/images/rgb2gray";
  fs::path input_path = (argc > 1) ? fs::path(argv[1]) : fs::path(default_path);

  auto image_files = collect_image_paths(input_path);
  if (image_files.empty()) {
    fprintf(stderr, "No images found at: %s\n", input_path.c_str());
    return 1;
  }

  for (const auto &file : image_files) {
    auto img_opt = load_rgb_image(file);
    if (!img_opt) {
      continue;
    }
    const ImageRGB &img = *img_opt;
    const int num_pixels = img.width * img.height;

    thrust::device_vector<u8> d_rgb = img.data;
    thrust::device_vector<u8> d_gray(num_pixels);
    std::vector<u8> host_gray(num_pixels);

    constexpr int BLOCK_THREADS = 256;
    constexpr int PIXELS_PER_BLOCK = BLOCK_THREADS * 4;
    dim3 Block(BLOCK_THREADS);
    dim3 Grid((num_pixels + PIXELS_PER_BLOCK - 1) / PIXELS_PER_BLOCK);

    rgb2gray_opt<BLOCK_THREADS><<<Grid, Block>>>(
        thrust::raw_pointer_cast(d_rgb.data()),
        thrust::raw_pointer_cast(d_gray.data()), num_pixels);

    thrust::copy(d_gray.begin(), d_gray.end(), host_gray.begin());

    bool ok = verify_cpu(img, host_gray);
    printf("%-18s | %4d x %-4d | grid=%4u | check=%s\n",
           file.filename().c_str(), img.width, img.height, Grid.x,
           ok ? "PASS" : "FAIL");
    if (!ok) {
      return 1;
    }

    fs::path out_file = file.parent_path() / "output_opt" /
                        (file.stem().string() + "_gray.png");
    save_gray_image(out_file, img.width, img.height, host_gray);
  }

  return 0;
}

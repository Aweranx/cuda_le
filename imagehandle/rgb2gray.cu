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
#include <sys/time.h>
#include <thrust/device_vector.h>
#include <time.h>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;

using u8 = unsigned char;

// 内存中按行优先、3 通道交错排布: [R0, G0, B0, R1, G1, B1, ...]
// 第 (row, col) 像素起始下标 = (row * width + col) * 3
struct ImageRGB {
  int width = 0;
  int height = 0;
  int channels = 3;
  std::vector<u8> data;
};

std::optional<ImageRGB> load_rgb_image(const fs::path &file_path) {
  int w = 0, h = 0, orig_channels = 0;
  // 第 5 个参数传 3：统一解码为 3 通道 RGB (8-bit/channel)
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
  const size_t num_bytes = static_cast<size_t>(w) * h * 3;
  img.data.assign(raw, raw + num_bytes);
  stbi_image_free(raw);
  return img;
}

bool save_gray_image(const fs::path &file_path, int width, int height,
                     const std::vector<u8> &gray) {
  if (file_path.has_parent_path()) {
    fs::create_directories(file_path.parent_path());
  }
  // comp = 1 表示单通道灰度图，stride_in_bytes = width
  return stbi_write_png(file_path.c_str(), width, height, 1, gray.data(),
                        width) != 0;
}

bool is_supported_image(const fs::path &p) {
  std::string ext = p.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](u8 c) { return static_cast<char>(std::tolower(c)); });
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

__device__ __forceinline__ u8 rgb_to_gray_u8(u8 r, u8 g, u8 b) {
  return static_cast<u8>(0.299f * r + 0.587f * g + 0.114f * b);
}

__global__ void rgb2gray(const u8 *d_in, u8 *d_out, int width, int height) {
  int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= width || row >= height) {
    return;
  }

  int gray_idx = row * width + col;
  int rgb_idx = gray_idx * 3;

  // 一次读取四个rgb值，刚好是三次连续读取
  if (col + 3 < width && (gray_idx & 3) == 0) {
    const uchar4 *in4 = reinterpret_cast<const uchar4 *>(d_in + rgb_idx);
    uchar4 p0 = in4[0]; // {R0, G0, B0, R1}
    uchar4 p1 = in4[1]; // {G1, B1, R2, G2}
    uchar4 p2 = in4[2]; // {B2, R3, G3, B3}

    uchar4 out;
    out.x = rgb_to_gray_u8(p0.x, p0.y, p0.z); // 像素 0: (R0, G0, B0)
    out.y = rgb_to_gray_u8(p0.w, p1.x, p1.y); // 像素 1: (R1, G1, B1)
    out.z = rgb_to_gray_u8(p1.z, p1.w, p2.x); // 像素 2: (R2, G2, B2)
    out.w = rgb_to_gray_u8(p2.y, p2.z, p2.w); // 像素 3: (R3, G3, B3)

    *reinterpret_cast<uchar4 *>(d_out + gray_idx) = out;
  } else {
    // 兜底：处理行尾不足 4 像素，
    // 或像 butterfly.jpg (width=493) 这样行首未 4 字节对齐的情况
    for (int k = 0; k < 4 && (col + k) < width; ++k) {
      int idx = gray_idx + k;
      int r_idx = idx * 3;
      d_out[idx] =
          rgb_to_gray_u8(d_in[r_idx], d_in[r_idx + 1], d_in[r_idx + 2]);
    }
  }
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
    printf("Loaded %-18s | %4d x %-4d | ch=%d | bytes=%zu | "
           "pixel(0,0)=(%u,%u,%u)\n",
           file.filename().c_str(), img.width, img.height, img.channels,
           img.data.size(), img.data[0], img.data[1], img.data[2]);

    // 拷贝到 GPU 显存，准备调用 rgb2gray kernel
    thrust::device_vector<u8> d_rgb = img.data;
    thrust::device_vector<u8> d_gray(static_cast<size_t>(img.width) *
                                     img.height);
    std::vector<u8> host_gray(static_cast<size_t>(img.width) * img.height);

    // 启动 rgb2gray CUDA kernel（2D Block + 2D Grid，每线程向量化处理 4 个像素）
    constexpr int TILE_W = 16;
    constexpr int TILE_H = 16;
    dim3 Block(TILE_W, TILE_H);
    dim3 Grid((img.width + TILE_W * 4 - 1) / (TILE_W * 4),
              (img.height + TILE_H - 1) / TILE_H);

    rgb2gray<<<Grid, Block>>>(thrust::raw_pointer_cast(d_rgb.data()),
                              thrust::raw_pointer_cast(d_gray.data()),
                              img.width, img.height);

    thrust::copy(d_gray.begin(), d_gray.end(), host_gray.begin());
    fs::path out_file =
        file.parent_path() / "output" / (file.stem().string() + "_gray.png");
    save_gray_image(out_file, img.width, img.height, host_gray);
  }

  return 0;
}

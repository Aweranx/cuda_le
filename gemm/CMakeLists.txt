# 自动将当前目录下每个 .cu 文件编译为独立可执行程序（链接 cuBLAS 方便做精度和性能对比）
file(GLOB GEMM_SOURCES CONFIGURE_DEPENDS "/*.cu")

foreach(src )
    get_filename_component(target_name  NAME_WE)
    add_executable( )
    target_link_libraries( PRIVATE CUDA::cudart CUDA::cublas)
endforeach()

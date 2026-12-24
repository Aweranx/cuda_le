# 自动将当前目录下每个 .cu 文件编译为独立可执行程序
file(GLOB IMAGEHANDLE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")

foreach(src ${IMAGEHANDLE_SOURCES})
    get_filename_component(target_name ${src} NAME_WE)
    add_executable(${target_name} ${src})
    target_include_directories(${target_name} SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/third_party/stb")
    target_link_libraries(${target_name} PRIVATE CUDA::cudart)
endforeach()

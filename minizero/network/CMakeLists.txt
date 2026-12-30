file(GLOB_RECURSE SRCS *.cpp)

add_library(network ${SRCS})
target_include_directories(
    network PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
    network PUBLIC
    utils
    ${TORCH_LIBRARIES}
)
string(TOUPPER "${GAME_TYPE}" _MZ_GAME_TYPE_UPPER)
if(MINIZERO_USE_ONNXRUNTIME AND _MZ_GAME_TYPE_UPPER STREQUAL "GALCON")
    target_compile_definitions(network PUBLIC MINIZERO_USE_ONNXRUNTIME=1)
    target_include_directories(network PUBLIC "${ONNXRUNTIME_INCLUDE_DIR}")
    target_link_libraries(network PUBLIC "${ONNXRUNTIME_LIBRARY}")
endif()

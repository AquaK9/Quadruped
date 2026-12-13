cmake_minimum_required(VERSION 3.18)
project(rl_sar VERSION 4.0.0 LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Quadruped SocketCAN requires Linux")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

find_package(Threads REQUIRED)
find_package(Torch REQUIRED)
find_package(yaml-cpp REQUIRED)

include(cmake/QuadrupedHardware.cmake)

add_library(quadruped_controller
    library/core/quadruped/controller.cpp
    library/core/quadruped/torch_policy.cpp
)
target_include_directories(quadruped_controller PUBLIC library/core/quadruped)
target_link_libraries(quadruped_controller PUBLIC ${TORCH_LIBRARIES} yaml-cpp)
separate_arguments(TORCH_COMPILE_OPTIONS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(quadruped_controller PUBLIC ${TORCH_COMPILE_OPTIONS})

add_executable(quadruped_real library/hardware/quadruped/quadruped_real.cpp)
target_include_directories(quadruped_real PRIVATE
    fsm_robot
    library/core/fsm
    library/core/logger
)
target_link_libraries(quadruped_real PRIVATE
    quadruped_controller
    quadruped_hardware_readonly
    Threads::Threads
)

foreach(test_name IN ITEMS fourbar_kinematics fourbar_leg_limits async_policy)
    add_executable(test_${test_name} library/hardware/quadruped/test_${test_name}.cpp)
    target_link_libraries(test_${test_name} PRIVATE quadruped_hardware_readonly Threads::Threads)
    target_compile_options(test_${test_name} PRIVATE -UNDEBUG)
    add_test(NAME quadruped_${test_name}_contract COMMAND test_${test_name})
endforeach()

option(USE_MUJOCO "Build the optional MuJoCo adapter" OFF)
if(USE_MUJOCO)
    find_path(MUJOCO_INCLUDE_DIR NAMES mujoco/mujoco.h REQUIRED)
    find_library(MUJOCO_LIBRARY NAMES mujoco REQUIRED)
    add_library(quadruped_mujoco_adapter library/core/quadruped/mujoco_adapter.cpp)
    target_include_directories(quadruped_mujoco_adapter PUBLIC "${MUJOCO_INCLUDE_DIR}")
    target_link_libraries(quadruped_mujoco_adapter PUBLIC quadruped_controller "${MUJOCO_LIBRARY}")
endif()

cmake_minimum_required(VERSION 3.20)
project(central_trading_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(ct_core
  src/rules.cpp
  src/metrics.cpp
  src/backtester.cpp
  src/io.cpp
  src/sweep.cpp
)
target_include_directories(ct_core PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(ct_core PUBLIC Threads::Threads)
if(NOT MSVC)
  target_compile_options(ct_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ct_engine apps/ct_engine.cpp)
target_link_libraries(ct_engine PRIVATE ct_core)

enable_testing()
add_executable(ct_tests tests/test_engine.cpp)
target_link_libraries(ct_tests PRIVATE ct_core)
add_test(NAME ct_tests COMMAND ct_tests)

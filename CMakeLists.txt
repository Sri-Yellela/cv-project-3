cmake_minimum_required(VERSION 3.14)
project(VirtualObjectAR VERSION 1.0 LANGUAGES CXX)

# Require C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --------------------------------------------------
# Locate OpenCV
set(OpenCV_DIR "C:/OpenCV/install")
find_package(OpenCV REQUIRED)

# --------------------------------------------------
# Define executables

# Object recognition (main system)
add_executable(object_recognition
  src/object_recognition.cpp
)

# Second classification method (KNN, alternative classifier)
add_executable(second_classifier
  src/2ndClassifMethod.cpp
)

# (You can optionally add other programs here if needed)

# --------------------------------------------------
# Include directories
target_include_directories(object_recognition PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
)

target_include_directories(second_classifier PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
)

# --------------------------------------------------
# Link libraries
target_link_libraries(object_recognition PRIVATE ${OpenCV_LIBS})
target_link_libraries(second_classifier PRIVATE ${OpenCV_LIBS})

# --------------------------------------------------
# Suppress common MSVC warnings
if(MSVC)
  foreach(target object_recognition second_classifier)
    target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(${target} PRIVATE
      /wd4996   # deprecated/unsafe functions (fopen, strcpy, etc.)
      /wd4244   # conversion from 'double' to 'float'
      /wd4267   # conversion from 'size_t' to smaller integer
      /wd26439  # suggestion to mark as noexcept
      /wd26495  # uninitialized member variable
      /wd6269   # ill-defined for-loop warnings
    )
  endforeach()
endif()

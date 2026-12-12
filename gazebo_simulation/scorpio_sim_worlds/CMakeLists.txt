cmake_minimum_required(VERSION 3.8)

project(scorpio_sim_worlds)

find_package(ament_cmake REQUIRED)

install(DIRECTORY worlds models DESTINATION share/${PROJECT_NAME})

# Puts share/scorpio_sim_worlds/models on GZ_SIM_RESOURCE_PATH, so worlds include their models as model://<name>
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/env-hooks/${PROJECT_NAME}.dsv.in")

ament_package()

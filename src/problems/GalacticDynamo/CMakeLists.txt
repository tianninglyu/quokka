if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME GalacticDynamo ADD_TEST OFF)
  add_test(NAME GalacticDynamoSmoke
    COMMAND GalacticDynamo ${QuokkaCode_SOURCE_DIR}/inputs/GalacticDynamo.toml
      "amr.n_cell=16 16 16" amr.blocking_factor=8 amr.max_grid_size=16
      amr.max_level=5 disk_galaxy.verify=1 regrid_interval=1 max_timesteps=3 plotfile_interval=-1 checkpoint_interval=-1
      disk_galaxy.vcirc_file=${QuokkaCode_SOURCE_DIR}/extern/agora_data/vcirc_with_constant_halo.csv
      disk_galaxy.particle_file=${QuokkaCode_SOURCE_DIR}/extern/agora_data/AgoraGalaxy_particles_LOW.txt
      "cooling.hdf5_data_file=\"${QuokkaCode_SOURCE_DIR}/extern/cooling/CloudyData_UVB=HM2012_resampled.h5\""
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_executable(GalacticDynamoRefinement testRefinement.cpp)
  if(AMReX_GPU_BACKEND MATCHES "CUDA")
    setup_target_for_cuda_compilation(GalacticDynamoRefinement)
  endif()
  add_test(NAME GalacticDynamoRefinement COMMAND GalacticDynamoRefinement)
  if(AMReX_MPI)
    add_test(NAME GalacticDynamoRefinementMPI
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:GalacticDynamoRefinement> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(GalacticDynamoRefinementMPI PROPERTIES PROCESSORS 2)
  endif()
endif()

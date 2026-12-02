if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME PPDisk ADD_TEST OFF)
  add_test(NAME PPDiskMeasure
    COMMAND PPDisk ../inputs/PPDisk.toml ${QuokkaTestParams}
      disk.measure=1 constant_dt=1e-5 max_timesteps=1 plotfile_interval=-1
      "amr.n_cell=32 32 16" amr.max_level=0
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
endif()

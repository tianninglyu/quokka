quokka_add_problem(JOB_NAME BetaCooling)

set(BetaCooling_Heating beta_cooling.irradiation_temperature=3.0)
set(BetaCooling_NoIrradiation beta_cooling.irradiation_temperature=0.0)
set(BetaCooling_TemperatureFloor beta_cooling.beta=0.01 temperature_floor=1.5)
set(BetaCooling_Disabled beta_cooling.enabled=0)

foreach(case IN ITEMS Heating NoIrradiation TemperatureFloor Disabled)
  add_test(NAME BetaCooling${case}
    COMMAND BetaCooling ../inputs/BetaCooling.toml ${QuokkaTestParams} ${BetaCooling_${case}}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
endforeach()

add_test(NAME BetaCoolingKeplerian
  COMMAND BetaCooling ../inputs/BetaCoolingKeplerian.toml ${QuokkaTestParams}
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)

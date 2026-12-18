file(GLOB_RECURSE SRCS *.cpp)
if(NOT GAME_TYPE STREQUAL "ATARI")
    list(FILTER SRCS EXCLUDE REGEX ".*/atari/.*")
endif()
if(NOT GAME_TYPE STREQUAL "GALCON")
    list(FILTER SRCS EXCLUDE REGEX ".*/galcon/.*")
endif()

add_library(environment ${SRCS})
target_include_directories(
    environment PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    base
    amazons
    atari
    breakthrough
    clobber
    conhex
    connect6
    dotsandboxes
    galcon
    go
    gomoku
    havannah
    hex
    killallgo
    linesofaction
    nogo
    othello
    rubiks
    santorini
    surakarta
    tictactoe
    stochastic
    stochastic/puzzle2048
    stochastic/tetrisblockpuzzle
)
target_link_libraries(
    environment
    config
    utils
)
if(GAME_TYPE STREQUAL "ATARI")
    target_link_libraries(
        environment
        ale::ale-lib
        ${OpenCV_LIBS}
    )
endif()

if(GAME_TYPE STREQUAL "GALCON")
    set(GALCON_BOT_ARENA_DIR "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena" CACHE PATH "Path to galcon-bot-arena repository")
    set(GALCON_SIM_CORE_CPP "${GALCON_BOT_ARENA_DIR}/galcon_bot_arena/sim/sim_core.cpp")
    if(NOT EXISTS "${GALCON_SIM_CORE_CPP}")
        message(FATAL_ERROR "Could not find galcon-bot-arena sim_core.cpp at '${GALCON_SIM_CORE_CPP}'. Pass -DGALCON_BOT_ARENA_DIR=/path/to/galcon-bot-arena.")
    endif()
    add_library(galcon_sim_core STATIC "${GALCON_SIM_CORE_CPP}")
    target_compile_options(galcon_sim_core PRIVATE -O3 -ffp-contract=off -fPIC -Wno-unused-function -Wno-sign-compare)
    target_include_directories(environment PRIVATE "${GALCON_BOT_ARENA_DIR}/galcon_bot_arena/sim")
    target_link_libraries(environment galcon_sim_core)
endif()

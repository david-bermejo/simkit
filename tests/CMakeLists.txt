function(simkit_add_test test_name test_source)
    add_executable(${test_name}
        ${test_source}
    )

    target_link_libraries(${test_name}
        PRIVATE
            simkit
    )

    add_test(
        NAME ${test_name}
        COMMAND ${test_name}
    )
endfunction()

# ------------------------------------------------------------------------------
# Compile-time static_assert tests
# ------------------------------------------------------------------------------

simkit_add_test(test_analysis_static
    compile_time/control/test_analysis_static.cpp
)

simkit_add_test(test_closed_loop_static
    compile_time/control/test_closed_loop_static.cpp
)

simkit_add_test(test_controllability_static
    compile_time/control/test_controllability_static.cpp
)

simkit_add_test(test_dlqr_static
    compile_time/control/test_dlqr_static.cpp
)

simkit_add_test(test_gramian_static
    compile_time/control/test_gramian_static.cpp
)

simkit_add_test(test_lqi_static
    compile_time/control/test_lqi_static.cpp
)

simkit_add_test(test_lqr_static
    compile_time/control/test_lqr_static.cpp
)

simkit_add_test(test_observability_static
    compile_time/control/test_observability_static.cpp
)

simkit_add_test(test_stability_static
    compile_time/control/test_stability_static.cpp
)

simkit_add_test(test_eigen_static
    compile_time/math/test_eigen_static.cpp
)

simkit_add_test(test_lyapunov_static
    compile_time/math/test_lyapunov_static.cpp
)

simkit_add_test(test_mat_static
    compile_time/math/test_mat_static.cpp
)

simkit_add_test(test_ordschur_static
    compile_time/math/test_ordschur_static.cpp
)

simkit_add_test(test_rank_static
    compile_time/math/test_rank_static.cpp
)

simkit_add_test(test_schur_static
    compile_time/math/test_schur_static.cpp
)
#include "simkit/models/dynamics/mass_damper.h"
#include "simkit/control/lqr.h"
#include "simkit/io/ostream.h"

#include <matplot/matplot.h>

#include <cstddef>
#include <vector>
#include <iostream>

int main() {
    const simkit::Mat<2, 2> A{
        0, 1,
        0, 0
    };

    const simkit::Mat<2, 1> B{
        0,
        1
    };

    const simkit::Mat<2, 2> Q{
        1, 0,
        0, 1
    };

    const simkit::Mat<1, 1> R{
        1
    };

    const auto K_gain = simkit::control::lqr(A, B, Q, R).k;

    std::cout << K_gain << std::endl;
    
    simkit::MassDamperSystem system{
        simkit::SystemConfig{
            .t0 = 0.0,
            .tf = 50.0,
            .solver = simkit::SolverConfig{
                .kind = simkit::SolverKind::RK4,
                .stepMode = simkit::SolverStepMode::FixedStep,
                .fixedStep = 0.05
            }
        }
    };

    system.plant() = simkit::MassDamper{
        simkit::MassDamper::Params{
            .mass = 2.0,
            .damping = 0.5
        }
    };

    system.plant().state() = simkit::Vec2{0.0, 0.0};

    const auto& config = system.config();

    const std::size_t num_steps =
        static_cast<std::size_t>((config.tf - config.t0) / config.solver.fixedStep);

    std::vector<double> time;
    std::vector<double> position;
    std::vector<double> velocity;

    time.reserve(num_steps + 1);
    position.reserve(num_steps + 1);
    velocity.reserve(num_steps + 1);

    system.simulate(
        simkit::MassDamperSystem::Input{},
        [&](double t, const simkit::MassDamperSystem::Output& output) {
            time.push_back(t);
            position.push_back(output.position);
            velocity.push_back(output.velocity);
        }
    );

    matplot::figure();

    matplot::plot(time, position)->line_width(2);
    matplot::hold(matplot::on);
    matplot::plot(time, velocity)->line_width(2);

    matplot::grid(matplot::on);
    matplot::xlabel("Time [s]");
    matplot::ylabel("Response");
    matplot::title("Mass-damper system response");
    matplot::legend({"position", "velocity"});

    matplot::show();

    return 0;
}
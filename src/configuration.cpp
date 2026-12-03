#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "configuration_types.hpp"

namespace py = pybind11;
using namespace brew;

void brewpy_bind_configuration(py::module_& m) {
    auto sphere = m.def_submodule("multiObjectTrackers");
    auto trajectory = m.def_submodule("multiObjectTrackers");
    using namespace brewpy_configuration;
    py::reinterpret_borrow<py::class_<OnboardPHD>>(py::type::of<OnboardPHD>())
        .def(py::init([](const Config& config) {
            OnboardFilter filter;
            auto phd = std::make_unique<OnboardPHD>();
            config.configure(filter, *phd, utils::sphere::angular_variance(config.measurement_sigma_deg));
            filter.set_application_config(config);
            phd->set_filter(filter.clone());
            phd->set_intensity(std::make_unique<Mix>());
            phd->set_birth_model(std::make_unique<Mix>());
            phd->set_cluster_object(std::make_shared<Cluster>(
                2.*std::sin(.5*utils::sphere::radians(config.cluster_eps_deg)), config.cluster_min_pts,
                std::vector<int>{0,1,2}, std::vector<double>{1.,1.,1.}));
            phd->set_detection_field(Eigen::MatrixXd(3,0), utils::sphere::radians(config.fov_radius_deg), config.prob_detection_out);
            return phd;
        }), py::arg("config"))
        .def_property_readonly("config", [](const OnboardPHD& phd) {
            return dynamic_cast<const OnboardFilter&>(phd.filter()).application_config();
        })
        .def("step", [](OnboardPHD& phd, const Eigen::MatrixXd& measurements, double dt, int frame,
                        const std::optional<Eigen::MatrixXd>& observers) {
            if (observers && phd.detection_radius() > 0.)
                phd.set_detection_field(utils::sphere::lonlat_directions(*observers), phd.detection_radius(),
                    phd.outside_detection_probability());
            return phd.step(measurements, dt, frame);
        }, py::arg("measurements_lonlat"), py::arg("dt_min"),
             py::arg("frame") = 0, py::arg("observer_lonlat") = py::none())
        .def("estimates", &OnboardPHD::estimates)
        .def("mixture", &OnboardPHD::mixture, py::arg("weight_min") = py::none())
        .def("report_mixture", [](const OnboardPHD& phd, const Eigen::MatrixXd& observer_lonlat) {
            auto result = std::make_unique<Mix>();
            const auto selected = phd.mixture();
            const auto centers = utils::sphere::lonlat_directions(observer_lonlat);
            if (centers.cols()) for (std::size_t i = 0; i < selected->size(); ++i)
                if (phd.filter().detection_probability(selected->component(i), centers,
                        phd.detection_radius(), 1., 0.) > 0.)
                    result->add_component(selected->component(i), selected->weight(i));
            return result;
        }, py::arg("observer_lonlat"));
    py::reinterpret_borrow<py::class_<GroundPHD>>(py::type::of<GroundPHD>())
        .def(py::init([](const Config& config, double sigma, double birth_position, double birth_rate,
                         int window, double dedup, double velocity_sigma) {
            GroundFilter filter;
            auto phd = std::make_unique<GroundPHD>();
            config.configure(filter, *phd, utils::sphere::angular_variance(sigma));
            filter.set_application_config(config, sigma, birth_position, birth_rate, window, dedup, velocity_sigma);
            phd->set_filter(filter.clone());
            phd->set_intensity(std::make_unique<GroundPHD::Mixture>());
            phd->set_birth_model(std::make_unique<GroundPHD::Mixture>());
            phd->set_detection_field(Eigen::MatrixXd(3,0), utils::sphere::radians(config.fov_radius_deg), config.prob_detection_out);
            return phd;
        }),
             py::arg("config"), py::arg("measurement_sigma_deg"), py::arg("birth_pos_var_deg2"),
             py::arg("birth_rate_var_deg2_min2"), py::arg("window_size") = 8,
             py::arg("dedup_deg") = 0., py::arg("velocity_sigma_deg_min") = 0.)
        .def_property_readonly("config", [](const GroundPHD& phd) {
            return dynamic_cast<const GroundFilter&>(phd.filter()).application_config();
        })
        .def_property_readonly("current_extracted_histories", [](const GroundPHD& tracker) {
            // Python may retain these arrays across updates that replace native storage.
            return tracker.current_extracted_histories();
        })
        .def("step", [](GroundPHD& phd, const Mix& reports, double dt, const Eigen::MatrixXd& observers,
                        const std::optional<std::vector<int>>& groups) {
            phd.set_measurement_components(reports);
            phd.set_grouped_detection_field(utils::sphere::lonlat_directions(observers), groups.value_or(std::vector<int>{}),
                phd.detection_radius(), phd.outside_detection_probability());
            return phd.step(Eigen::MatrixXd(3,0), dt);
        }, py::arg("mixture"), py::arg("dt_min"),
             py::arg("observer_lonlat"), py::arg("observer_groups") = py::none())
        .def("track_histories", &GroundPHD::track_histories)
        .def("estimates", &GroundPHD::estimates)
        .def("extracted_cardinality", &GroundPHD::extracted_cardinality);
    auto fusion = m.def_submodule("utils").def_submodule("fusion");
    py::class_<Fusion>(fusion, fusion_name)
        .def(py::init<double>(), py::arg("gate_deg") = 5.)
        .def("reduce", &Fusion::reduce, py::arg("mixture"))
        .def_static("unite", [](py::args inputs) {
            std::vector<const Mix*> mixtures;
            for (auto input : inputs) mixtures.push_back(py::cast<const Mix*>(input));
            return Fusion::unite(mixtures);
        })
        .def("fuse_rings", [](const Fusion& fusion,
                             const std::vector<std::vector<const Mix*>>& reports) {
            auto result = fusion.fuse_rings(reports);
            py::list rings;
            for (auto& ring : result.rings) rings.append(py::cast(std::move(ring)));
            return py::make_tuple(rings, py::cast(std::move(result.pooled)));
        }, py::arg("ordered_reports"))
        .def("handoff_rings", [](const Fusion& fusion,
                                const std::vector<std::vector<OnboardPHD*>>& trackers,
                                const std::vector<std::vector<const Mix*>>& reports) {
            auto result = fusion.handoff_rings(trackers, reports);
            py::list rings;
            for (auto& ring : result.rings) rings.append(py::cast(std::move(ring)));
            return py::make_tuple(rings, py::cast(std::move(result.pooled)));
        }, py::arg("ordered_trackers"), py::arg("ordered_reports"));
}

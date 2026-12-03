"""Generate the brewpy pybind11 module from annotated C++ headers.

    python generator_files/generate_pybind.py --brew brew --out build/bindings_generated.cpp
"""

import re
import argparse
import json
from pathlib import Path
from dataclasses import dataclass, field as dfield
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Annotation model + parser (reads BREW's shared @mex metadata)
# ---------------------------------------------------------------------------
@dataclass
class Field:
    name: str
    type: str
    matlab_name: str

@dataclass
class DynamicsDef:
    name: str
    header: str
    args: List[Tuple[str, str]]
    fixed_state_dim: int = 0
    binding: dict = dfield(default_factory=dict)

@dataclass
class ModelDef:
    name: str
    header: str
    cpp_type: str
    fields: List[Field]
    is_trajectory: bool = False
    base_model: str = ""
    extract_extra: List[Field] = dfield(default_factory=list)
    create_handle_fields: List[Tuple[str, str]] = dfield(default_factory=list)
    create_mat_fields: List[Tuple[str, str]] = dfield(default_factory=list)
    create_int_fields: List[str] = dfield(default_factory=list)
    create_int_vec_fields: List[str] = dfield(default_factory=list)
    binding: dict = dfield(default_factory=dict)

@dataclass
class FilterDef:
    name: str
    header: str
    dist: str
    setters: List[Tuple[str, str]]
    handle_setters: List[Tuple[str, str]] = dfield(default_factory=list)
    config_fields: List[str] = dfield(default_factory=list)

@dataclass
class RFSDef:
    name: str
    header: str
    params: List[Tuple[str, str, str]]
    init_methods: List[str] = dfield(default_factory=list)
    has_cardinality: bool = False
    has_track_histories: bool = False
    has_birth_weights: bool = False
    has_cluster_object: bool = False
    optional_params: List[Tuple[str, str]] = dfield(default_factory=list)
    config_fields: List[str] = dfield(default_factory=list)
    binding: dict = dfield(default_factory=dict)

@dataclass
class ClusteringDef:
    name: str
    header: str
    args: List[Tuple[str, str]]
    binding: dict = dfield(default_factory=dict)

@dataclass
class IcpDef:
    name: str
    header: str
    namespace: str
    args: List[Tuple[str, str]]
    params: List[Tuple[str, str, str]] = dfield(default_factory=list)


def to_snake(name: str) -> str:
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s = re.sub(r"([a-z\d])([A-Z])", r"\1_\2", s)
    return s.lower()

def model_key(m) -> str:
    return to_snake(m.name)

def pluralize(name: str) -> str:
    if name.endswith("sis"):
        return name[:-2] + "es"
    if name.endswith(("s", "x", "z")):
        return name + "es"
    return name + "s"

def parse_fields(s: str) -> List[Field]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        t = part.split(":")
        out.append(Field(t[0].strip(), t[1].strip(),
                         t[2].strip() if len(t) > 2 else pluralize(t[0].strip())))
    return out

def parse_args_str(s: str) -> List[Tuple[str, str]]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        t = part.split(":")
        out.append((t[0].strip(), ":".join(x.strip() for x in t[1:])))
    return out

def parse_params_str(s: str) -> List[Tuple[str, str, str]]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        t = part.split(":")
        out.append((t[0].strip(), t[1].strip(), t[2].strip()))
    return out

def parse_mex_block(lines: List[str], start: int) -> dict:
    tags = {}
    m = re.search(r"@mex\s+(\w+)", lines[start])
    if m:
        tags["_category"] = m.group(1)
    i = start + 1
    while i < len(lines):
        line = lines[i].strip()
        if not line.startswith("//"):
            break
        content = line.lstrip("/").strip()
        if not content.startswith("@mex_"):
            break
        m2 = re.match(r"@mex_(\w+)\s+(.*)", content)
        if m2:
            tags[m2.group(1)] = m2.group(2).strip()
        i += 1
    return tags

def scan_headers(root: Path):
    dynamics, models_list, filters = [], [], []
    rfs_types, clustering, icp_types = [], [], []
    for hpp in sorted(root.rglob("*.hpp")):
        header = str(hpp.relative_to(root)).replace("\\", "/")
        lines = hpp.read_text(encoding="utf-8").split("\n")
        for i, line in enumerate(lines):
            if "@mex " in line and "@mex_" not in line:
                tags = parse_mex_block(lines, i)
                cat = tags.get("_category", "")
                if cat == "dynamics":
                    dynamics.append(DynamicsDef(
                        tags["name"], header, parse_args_str(tags.get("args", "")),
                        int(tags.get("fixed_state_dim", "0"))))
                elif cat == "model":
                    name = tags["name"]
                    if "trajectory" in tags:
                        models_list.append(ModelDef(name, header, f"models::{name}<>", [],
                                                    is_trajectory=True, base_model=tags["trajectory"]))
                    else:
                        models_list.append(ModelDef(
                            name, header, f"models::{name}<>",
                            parse_fields(tags.get("fields", "")),
                            extract_extra=parse_fields(tags.get("extract_extra", "")),
                            create_handle_fields=parse_args_str(tags.get("create_handle_fields", "")),
                            create_mat_fields=parse_args_str(tags.get("create_mat_fields", "")),
                            create_int_fields=[s.strip() for s in
                                               tags.get("create_int_fields", "").split(",") if s.strip()],
                            create_int_vec_fields=[s.strip() for s in
                                                   tags.get("create_int_vec_fields", "").split(",") if s.strip()]))
                elif cat == "filter":
                    filters.append(FilterDef(tags["name"], header, tags.get("dist", ""),
                                             parse_args_str(tags.get("setters", "")),
                                             handle_setters=parse_args_str(tags.get("handle_setters", "")),
                                             config_fields=[s.strip() for s in tags.get("config", "").split(",") if s.strip()]))
                elif cat == "rfs":
                    has = [s.strip() for s in tags.get("has", "").split(",")]
                    rfs_types.append(RFSDef(
                        tags["name"], header, parse_params_str(tags.get("params", "")),
                        init_methods=[s.strip() for s in tags.get("init", "").split(",") if s.strip()],
                        has_cardinality="cardinality" in has,
                        has_track_histories="track_histories" in has,
                        has_birth_weights="birth_weights" in has,
                        has_cluster_object="cluster_object" in has,
                        optional_params=parse_args_str(tags.get("optional_params", "")),
                        config_fields=[s.strip() for s in tags.get("config", "").split(",") if s.strip()]))
                elif cat == "clustering":
                    clustering.append(ClusteringDef(tags["name"], header,
                                                    parse_args_str(tags.get("args", ""))))
                elif cat == "icp":
                    icp_types.append(IcpDef(tags["name"], header,
                                            tags.get("namespace", "utils::registration"),
                                            parse_args_str(tags.get("args", "")),
                                            parse_params_str(tags.get("params", ""))))
    metadata = {(entry['kind'], entry.get('name')): entry for entry in scan_python(root)}
    for kind, group in [('dynamics', dynamics), ('model', models_list), ('rfs', rfs_types), ('clustering', clustering)]:
        for definition in group:
            definition.binding = metadata.get((kind, definition.name), {})
    return dynamics, models_list, filters, rfs_types, clustering, icp_types


def scan_python(root):
    entries = []
    kinds = {'class', 'enum', 'function', 'library', 'sample_cloud', 'registration',
             'model', 'dynamics', 'clustering', 'rfs', 'icp', 'configuration',
             'density_fusion', 'density_extension'}
    for path in sorted(root.rglob('*.hpp')):
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip().startswith('// @python '):
                entry = json.loads(line.split('@python ', 1)[1])
                if entry.get('kind') not in kinds:
                    raise ValueError(f'Unknown @python binding kind in {path}: {entry.get("kind")}')
                entry['header'] = path.relative_to(root).as_posix()
                entries.append(entry)
    return entries


# ---------------------------------------------------------------------------
# pybind11 emitters
# ---------------------------------------------------------------------------
CPP_ARG = {"int": "int", "scalar": "double", "double": "double",
           "vec": "Eigen::VectorXd", "mat": "Eigen::MatrixXd",
           "ivec": "std::vector<int>", "fvec": "std::vector<double>"}

def emit_includes(defs_headers):
    L = ["// Auto-generated from BREW header annotations. DO NOT EDIT.",
         "#include <pybind11/pybind11.h>", "#include <pybind11/stl.h>",
         "#include <pybind11/eigen.h>", "#include <pybind11/functional.h>", "#include <Eigen/Dense>",
         "#include <memory>", "#include <stdexcept>", "#include <string>",
         "#include <utility>", "#include <vector>", ""]
    for h in sorted(defs_headers):
        L.append(f'#include "{h}"')
    L += ["", "namespace py = pybind11;", "using namespace brew;", ""]
    return "\n".join(L)

def emit_config_parsers(definitions):
    """Map named arguments to native Config fields; C++ owns types and defaults."""
    L = []
    for definition in definitions:
        if not definition.config_fields:
            continue
        L.extend([
            'template<class Owner>',
            f'static typename Owner::Config brewpy_{definition.name}_config(const py::kwargs& kwargs) {{',
            '  typename Owner::Config config;',
            '  for (auto item : kwargs) {',
            '    const auto name = py::cast<std::string>(item.first);',
        ])
        for i, name in enumerate(definition.config_fields):
            L.append(f'    {"else " if i else ""}if (name == "{name}") '
                     f'config.{name} = py::cast<decltype(config.{name})>(item.second);')
        L.extend([f'    else throw py::type_error("Unknown {definition.name} configuration field: " + name);',
                  '  }', '  return config;', '}'])
    return "\n".join(L)

def emit_dynamics(dynamics):
    L = ['  auto dyn = m.def_submodule("dynamics");',
         '  py::class_<dynamics::DynamicsBase<>, std::shared_ptr<dynamics::DynamicsBase<>>>(dyn, "DynamicsBase")',
         '      .def("set_impulse_model", &dynamics::DynamicsBase<>::set_impulse_model, py::arg("model"))',
         '      .def_property_readonly("impulse_model", &dynamics::DynamicsBase<>::impulse_model, py::return_value_policy::reference_internal)',
         '      .def("state_names", &dynamics::DynamicsBase<>::state_names)',
         '      .def("is_lti", &dynamics::DynamicsBase<>::is_lti)',
         '      .def("propagate_extent", &dynamics::DynamicsBase<>::propagate_extent);']
    for d in dynamics:
        impl = f"dynamics::{d.name}<>"
        bound = f"BrewpyDynamicsAdapter<{impl}>" if d.fixed_state_dim else impl
        types = ", ".join(CPP_ARG[t] for _, t in d.args)
        args = "".join(f', py::arg("{n}")' for n, _ in d.args)
        init = f".def(py::init<{types}>(){args})" if d.args else ".def(py::init<>())"
        L.append(f'  py::class_<{bound}, dynamics::DynamicsBase<>, '
                 f'std::shared_ptr<{bound}>>(dyn, "{d.name}")\n      {init}')
        # Nonlinear dynamics need the evaluation state for their Jacobian and input map.
        # Keep the dt-only convenience overload, but make it deterministic by evaluating at
        # the zero state instead of relying on Eigen's empty or uninitialised default vector.
        for py_name, cpp_name in (("state_matrix", "get_state_mat"),
                                  ("input_matrix", "get_input_mat")):
            L.append(f'      .def("{py_name}", [](const {bound}& d, double dt, '
                     f'const Eigen::VectorXd& x) {{ return d.{cpp_name}(dt, x); }}, '
                     f'py::arg("dt"), py::arg("state"))')
            L.append(f'      .def("{py_name}", [](const {bound}& d, double dt) {{ '
                     f'const auto names = d.state_names(); '
                     f'return d.{cpp_name}(dt, Eigen::VectorXd::Zero(names.size())); }}, '
                     f'py::arg("dt"))')
        L.append(f'      .def("propagate", [](const {bound}& d, double dt, '
                 f'const Eigen::VectorXd& x, const Eigen::VectorXd& input) {{ return d.propagate_state(dt, x, input); }}, '
                 f'py::arg("dt"), py::arg("state"), py::arg("input")=Eigen::VectorXd{{}})')
        for method in d.binding.get('methods', []):
            L.append(f'      .def("{method}", &{bound}::{method})')
        L[-1] += ";"
    return "\n".join(L)

def emit_clustering(clustering):
    L = ['  auto clt = m.def_submodule("utils").def_submodule("clustering");',
         '  py::class_<utils::clustering::ClusterBase, std::shared_ptr<utils::clustering::ClusterBase>>(clt, "ClusterBase");']
    for c in clustering:
        if c.binding.get('standalone'):
            T = 'utils::clustering::' + c.name
            types = ', '.join(CPP_ARG[t] for _, t in c.args)
            args = ''.join(f', py::arg("{n}")' for n, _ in c.args)
            L.append(f'  py::class_<{T}>(clt, "{c.name}").def(py::init<{types}>(){args})')
            for method, params in c.binding['methods']:
                args = ''.join(f', py::arg("{n}")' for n in params)
                L.append(f'      .def("{method}", &{T}::{method}{args})')
            L[-1] += ';'
            continue
        tmap = {"vec": "std::vector<double>", "ivec": "std::vector<int>",
                "int": "int", "scalar": "double", "double": "double"}
        types = ", ".join(tmap[t] for _, t in c.args)
        args = "".join(f', py::arg("{n}")' for n, _ in c.args)
        L.append(f'  py::class_<utils::clustering::{c.name}, utils::clustering::ClusterBase, '
                 f'std::shared_ptr<utils::clustering::{c.name}>>(clt, "{c.name}")')
        L.append(f'      .def(py::init<{types}>(){args})')
        L.append(f'      .def("cluster", &utils::clustering::{c.name}::cluster, py::arg("Z"));')
    return "\n".join(L)

def emit_filters(filters):
    L = ['  auto flt = m.def_submodule("filters");']
    for dist in sorted({f.dist for f in filters}):
        L.append(f'  brewpy_bind_filter<models::{dist}<>>(flt, "{dist}Filter");')
    for f in filters:
        T = f"filters::{f.name}<>"
        L.append(f'  py::class_<{T}, filters::Filter<models::{f.dist}<>>>(flt, "{f.name}")')
        L.append("      .def(py::init<>())")
        if f.config_fields:
            L.append(f'      .def(py::init([](py::kwargs kwargs) {{ return std::make_unique<{T}>('
                     f'brewpy_{f.name}_config<{T}>(kwargs)); }}))')
        L.append(f'      .def("set_dynamics", &{T}::set_dynamics, py::arg("dyn"))')
        for meth, arg in (("set_process_noise", "Q"), ("set_measurement_jacobian", "H"),
                          ("set_measurement_noise", "R")):
            if meth == "set_measurement_jacobian":
                L.append(f'      .def("{meth}", &{T}::{meth}, py::arg("{arg}"))')
            else:
                L.append(f'      .def("{meth}", []({T}& f, const Eigen::MatrixXd& {arg}) '
                         f'{{ f.{meth}({arg}); }}, py::arg("{arg}"))')
        for sname, stype in f.setters:
            if stype in ("mat", "vec"):
                ct = CPP_ARG[stype]
                L.append(f'      .def("set_{sname}", []({T}& f, const {ct}& v) '
                         f'{{ f.set_{sname}(v); }}, py::arg("{sname}"))')
            else:
                L.append(f'      .def("set_{sname}", &{T}::set_{sname}, py::arg("{sname}"))')
        for sname, _ in f.handle_setters:
            L.append(f'      .def("set_{sname}", &{T}::set_{sname}, py::arg("{sname}"))')
        L[-1] += ";"
    return "\n".join(L)

def _accessor(cpp_type, field):
    n, t = field.name, field.type
    if t in ("vec",):
        return (f'.def_property_readonly("{n}", []({cpp_type}& c) '
                f'{{ return Eigen::VectorXd(c.{n}()); }})')
    if t in ("mat",):
        return (f'.def_property_readonly("{n}", []({cpp_type}& c) '
                f'{{ return Eigen::MatrixXd(c.{n}()); }})')
    # scalar: wrap in a const-lambda so the const overload is selected unambiguously
    # (models expose both `T name() const` and `T& name()`, making &Type::name ambiguous).
    return (f'.def_property_readonly("{n}", [](const {cpp_type}& c) '
            f'{{ return c.{n}(); }})')

def emit_models(models_list):
    L = ['  auto mdl = m.def_submodule("models");']
    for mo in models_list:
        T = mo.cpp_type
        if mo.is_trajectory:
            L.append(f'  brewpy_bind_trajectory<{T}, models::{mo.base_model}<>>(mdl, "{mo.name}");')
            L.append(f'  brewpy_bind_mixture<{T}>(mdl, "{mo.name}Mixture");')
            continue
        if mo.binding.get('constructor'):
            params = mo.binding['constructor']
            init = f'.def(py::init<{", ".join(p[1] for p in params)}>(){argument_annotations(params)})'
        else:
            types = ", ".join(CPP_ARG[f.type] for f in mo.fields)
            args = "".join(f', py::arg("{f.name}")' for f in mo.fields)
            init = f'.def(py::init<{types}>(){args})'
        L.append(f'  py::class_<{T}>(mdl, "{mo.name}")')
        L.append(f'      {init}')
        accs = [_accessor(T, f) for f in mo.fields + mo.extract_extra]
        for a in accs:
            L.append(f"      {a}")
        for n in mo.create_int_fields:
            L.append(f'      .def_property_readonly("{n}", [](const {T}& c) {{ return c.{n}(); }})')
        for n in mo.create_int_vec_fields:
            L.append(f'      .def_property_readonly("{n}", [](const {T}& c) {{ return c.{n}(); }})')
        for method in mo.binding.get('methods', []):
            L.append(f'      .def("{method}", &{T}::{method})')
        for name in mo.binding.get('properties', []):
            L.append(f'      .def_property_readonly("{name}", &{T}::{name})')
        for name, getter, setter in mo.binding.get('readwrite_methods', []):
            L.append(f'      .def_property("{name}", &{T}::{getter}, &{T}::{setter})')
        state = "models::CategoricalIntent"
        L.append(f'      .def_property("intent", [](const {T}& d) {{ return d.template augmentation<{state}>(); }}, '
                 f'[]({T}& d, {state} state) {{ d.set_augmentation(std::move(state)); }})')
        L.append(f'      .def("clear_augmentation", &{T}::clear_augmentation)')
        L[-1] += ";"
        L.append(f'  brewpy_bind_mixture<{T}>(mdl, "{mo.name}Mixture");')
    return "\n".join(L)


def emit_rfs(models_list, rfs_types, filters):
    L = []
    for mo in models_list:
        if not any(f.dist == mo.name for f in filters):
            continue
        T, MT = mo.cpp_type, f'models::Mixture<{mo.cpp_type}>'
        sub = model_key(mo) + '_mod'
        L.append(f'  auto {sub} = m.def_submodule("multiObjectTrackers");')
        for r in rfs_types:
            RT, FT = f'multiObjectTrackers::{r.name}<{T}>', f'filters::Filter<{T}>'
            kwargs = ', py::kwargs kwargs' if r.config_fields else ''
            config = f', brewpy_{r.name}_config<{RT}>(kwargs)' if r.config_fields else ''
            variable = f'{model_key(mo)}_{r.name}'
            L.append(f'  auto {variable} = py::class_<{RT}>({sub}, "{mo.name}{r.name}")')
            L += ['      .def(py::init<>())',
                  f'      .def(py::init([](const {FT}& f{kwargs}) {{ return std::make_unique<{RT}>(f{config}); }}), py::arg("filter"))',
                  f'      .def("set_filter", []({RT}& p, const {FT}& f) {{ p.set_filter(f.clone()); }}, py::arg("filter"))']
            if r.binding['birth'] == 'terms':
                L += [f'      .def("set_birth_model", []({RT}& p, const {MT}& b, double pb) {{ p.set_birth_model(b.clone(), pb); }}, py::arg("birth"), py::arg("p_birth"))',
                      f'      .def("set_birth_terms", []({RT}& p, const std::vector<const {MT}*>& mixes, const std::vector<double>& probabilities) {{',
                      '        if (mixes.size() != probabilities.size()) throw py::value_error("One probability is required per birth mixture");',
                      f'        std::vector<std::pair<std::unique_ptr<{MT}>, double>> terms;',
                      '        for (std::size_t i=0; i<mixes.size(); ++i) terms.emplace_back(mixes[i]->clone(), probabilities[i]);',
                      '        p.set_birth_terms(std::move(terms)); }, py::arg("mixtures"), py::arg("p_births"))']
            else:
                L.append(f'      .def("set_birth_model", []({RT}& p, const {MT}& b) {{ p.set_birth_model(b.clone()); }}, py::arg("birth"))')
            for method in r.init_methods:
                L.append(f'      .def("{method}", []({RT}& p, const {MT}& mix) {{ p.{method}(mix.clone()); }})')
            for setter in ['prob_detection','prob_survive','clutter_rate','clutter_density','max_history'] + [x[0] for x in r.params + r.optional_params]:
                L.append(f'      .def("set_{setter}", &{RT}::set_{setter}, py::arg("{setter}"))')
            if r.has_cluster_object:
                L.append(f'      .def("set_cluster_object", &{RT}::set_cluster_object)')
            if r.has_birth_weights:
                L.append(f'      .def("set_birth_weights", &{RT}::set_birth_weights)')
            if r.has_cardinality:
                L.append(f'      .def("estimated_cardinality", &{RT}::estimated_cardinality)')
            if r.has_track_histories:
                L.append(f'      .def("track_histories", &{RT}::track_histories)')
            L += [f'      .def("predict", &{RT}::predict, py::arg("timestep"), py::arg("dt"))',
                  f'      .def("correct", &{RT}::correct, py::arg("measurements"))',
                  f'      .def("cleanup", &{RT}::cleanup)',
                  f'      .def("latest", []({RT}& p) {{ return brewpy_latest<{RT}, {MT}>(p); }});',
                  f'  brewpy_rfs_operations<{RT}, {T}>({variable});',
                  f'  {sub}.def("{r.name}", [](const {FT}& filter{kwargs}) {{ return std::make_unique<{RT}>(filter{config}); }}, py::arg("filter"));']
    return '\n'.join(L)


def module_expression(namespace):
    return 'm' + ''.join(f'.def_submodule("{part}")' for part in namespace.split('.'))


def argument_annotations(params):
    return ''.join(f', py::arg("{p[0]}")' + (f' = {p[2]}' if len(p) > 2 else '') for p in params)


def emit_python(entries, phase):
    L = []
    for index, e in enumerate(entries):
        if e.get('phase', 'late') != phase:
            continue
        kind = e['kind']
        if kind not in {'class','enum','function','library','sample_cloud','registration'}:
            continue
        module = 'extra_' + str(index)
        L += ['  {', f'  auto {module} = {module_expression(e.get("namespace", "models"))};']
        if kind == 'class':
            T = e['type']
            holder = (f', {e["base"]}' if e.get('base') else '') + (f', std::shared_ptr<{T}>' if e.get('shared') else '')
            L.append(f'  py::class_<{T}{holder}>({module}, "{e["name"]}")')
            for params in e.get('constructors', []):
                L.append(f'      .def(py::init<{", ".join(p[1] for p in params)}>(){argument_annotations(params)})')
            if e.get('field_constructor'):
                params = e['field_constructor']
                L.append(f'      .def(py::init([]({", ".join(p[1]+" "+p[0] for p in params)}) {{ auto result = std::make_shared<{T}>();')
                L.extend(f'        result->{p[0]} = {p[0]};' for p in params)
                if e.get('validate'): L.append('        result->validate();')
                L.append(f'        return result; }}){argument_annotations(params)})')
            if e.get('kwargs'):
                L += [f'      .def(py::init([](py::kwargs kwargs) {{ {T} config;',
                      '        for (auto item : kwargs) { const auto name = py::cast<std::string>(item.first);']
                for i, field in enumerate(e.get('fields', [])):
                    L.append(f'          {"else " if i else ""}if (name == "{field}") config.{field} = py::cast<decltype(config.{field})>(item.second);')
                L += [f'          else throw py::type_error("Unknown {e["name"]} setting: " + name);', '        } return config; }))',
                      f'      .def("__copy__", [](const {T}& c) {{ return c; }})',
                      f'      .def("__deepcopy__", [](const {T}& c, py::dict) {{ return c; }})']
            for field in e.get('fields', []): L.append(f'      .def_readwrite("{field}", &{T}::{field})')
            for field in e.get('readonly', []): L.append(f'      .def_readonly("{field}", &{T}::{field})')
            for prop in e.get('properties', []): L.append(f'      .def_property_readonly("{prop}", [](const {T}& c) {{ return c.{prop}(); }})')
            for method in e.get('methods', []): L.append(f'      .def("{method}", &{T}::{method})')
            for method, params in e.get('method_args', []):
                L.append(f'      .def("{method}", &{T}::{method}{argument_annotations(params)})')
            L[-1] += ';'
        elif kind == 'enum':
            L.append(f'  py::enum_<{e["type"]}>({module}, "{e["name"]}")')
            L.extend(f'      .value("{name}", {e["type"]}::{name})' for name in e['values'])
            L[-1] += ';'
        elif kind == 'function':
            params = e['params']; function = e.get('function', e['namespace'].replace('.', '::') + '::' + e['name'])
            arguments = ', '.join(p[0] for p in params)
            result = f'return {function}({arguments});'
            if e.get('output'):
                output = e['output']
                result = f'{output[1]} output; auto result = {function}({arguments}, output); return py::make_tuple(result, output);'
            if e.get('return_fields'):
                fields = ', '.join('result.'+name for name in e['return_fields'])
                result = f'auto result = {function}({arguments}); return py::make_tuple({fields});'
            L.append(f'  {module}.def("{e["name"]}", []({", ".join(p[1]+" "+p[0] for p in params)}) {{ {result} }}{argument_annotations(params)});')
        elif kind == 'library':
            T, cloud = e['type'], e['cloud']
            L += [f'  py::class_<{T}, std::shared_ptr<{T}>>({module}, "{e["name"]}")',
                  '      .def(py::init<>())',
                  f'      .def("add", []({T}& library, const Eigen::MatrixXd& points) {{ return library.add({cloud}(points)); }}, py::arg("points"))',
                  f'      .def("add", []({T}& library, const Eigen::MatrixXd& points, const Eigen::MatrixXd& normals) {{ return library.add({cloud}(points, normals)); }}, py::arg("points"), py::arg("normals"))',
                  f'      .def("add", []({T}& library, std::shared_ptr<{cloud}> cloud, const Eigen::Matrix3d& axes, const Eigen::Vector3d& centroid) {{ return library.add(std::move(cloud), axes, centroid); }}, py::arg("cloud"), py::arg("axes"), py::arg("centroid"))',
                  f'      .def("get", &{T}::get).def("size", &{T}::size)',
                  f'      .def("get_pca_axes", &{T}::get_pca_axes).def("get_pca_centroid", &{T}::get_pca_centroid);']
        elif kind == 'sample_cloud':
            L.append(f'  {module}.def("{e["name"]}", [](const Eigen::MatrixXd& points, int count) {{ return Eigen::MatrixXd({e["function"]}({e["type"]}(points), count).points()); }}, py::arg("points"), py::arg("count"));')
        elif kind == 'registration':
            T = e['base']
            L += [f'  py::class_<{T}, std::shared_ptr<{T}>>({module}, "{e["name"]}")',
                  f'      .def("set_params", &{T}::set_params)',
                  f'      .def("params", &{T}::params)',
                  f'      .def("align", &{T}::align, py::arg("source"), py::arg("target"), py::arg("R_init")=Eigen::Matrix3d::Identity(), py::arg("t_init")=Eigen::Vector3d::Zero())',
                  f'      .def("log_likelihood", &{T}::log_likelihood);']
        L.append('  }')
    return '\n'.join(L)


def emit_icp(definitions, entries):
    config = next(e for e in entries if e['kind']=='registration')
    base, params_type, cloud = config['base'], config['params'], config['cloud']
    L = [f'  auto registration = {module_expression(config["namespace"])};']
    for d in definitions:
        T=d.namespace+'::'+d.name
        L.append(f'  py::class_<{T}, {base}, std::shared_ptr<{T}>>(registration, "{d.name}")')
        if d.args:
            # Shared annotation conversion policies: clone an interface and wrap a matrix cloud.
            declarations, expressions, args = [], [], ''
            for name, policy in d.args:
                if policy.startswith('clone:'):
                    declarations.append(f'std::shared_ptr<{d.namespace}::{policy.split(":")[1]}> {name}')
                    expressions.append(name+'->clone()')
                elif policy == 'mat_pc':
                    declarations.append(f'const Eigen::MatrixXd& {name}')
                    expressions.append(f'{cloud}({name})')
                else: raise ValueError(f'Unknown constructor conversion: {policy}')
                args += f', py::arg("{name}")'
            L.append(f'      .def(py::init([]({", ".join(declarations)}) {{ return std::make_shared<{T}>({", ".join(expressions)}); }}){args})')
        else: L.append('      .def(py::init<>())')
        params=[[n,CPP_ARG.get(t,t),v] for n,t,v in d.params]
        declarations=', '.join(p[1]+' '+p[0] for p in params)
        assignments=' '.join(f'config.{p[0]}={p[0]};' for p in params)
        L.append(f'      .def("set_params", []({T}& obj, {declarations}) {{ {params_type} config; {assignments} obj.set_params(config); }}{argument_annotations(params)})')
        extra = next((e for e in entries if e['kind']=='icp' and e['name']==d.name), {})
        for method in extra.get('methods', []):
            L.append(f'      .def("{method}", &{T}::{method})')
        for method in extra.get('static_methods', []):
            L.append(f'      .def_static("{method}", &{T}::{method})')
        L[-1] += ';'
    return '\n'.join(L)


def generate(brew_root: Path) -> str:
    """Deterministic aggregate used by annotation tests and source inspection."""
    files = generate_sources(brew_root)
    return "\n".join(files.values())


def generate_sources(brew_root: Path):
    """Separate template instantiations so coverage does not exhaust compiler memory."""
    dynamics, models, filters, rfs, clustering, icp = scan_headers(brew_root / "include")
    metadata = scan_python(brew_root / "include")
    headers = {d.header for group in (dynamics, models, filters, rfs, clustering, icp) for d in group}
    headers.update(e["header"] for e in metadata)
    headers.update(f"brew/models/merge/{model_key(model)}.hpp" for model in models)
    common = emit_includes(headers) + '\n' + emit_config_parsers([*filters, *rfs])
    common += '\n' + (Path(__file__).parent / "pybind_static.cpp.in").read_text(encoding="utf-8")
    files = {"bindings_common.hpp": '#pragma once\n' + common}
    declarations, model_calls, rfs_calls = [], [], []
    for model in sorted(models, key=lambda m: m.is_trajectory):
        name = model_key(model)
        matched = [f for f in filters if f.dist == model.name]
        function = f'brewpy_model_{name}'
        declarations.append(f'void {function}(py::module_&);')
        model_calls.append(f'  {function}(m);')
        content = ['#include "bindings_common.hpp"']
        fusion = next((e for e in metadata if e['kind']=='density_fusion' and e['model']==model.name), None)
        has_gci = fusion is not None
        gci_header = fusion['header'] if fusion else '' 
        if has_gci:
            content.append(f'#include "{gci_header}"')
        content += [f'void {function}(py::module_& m) {{', emit_models([model]), emit_filters(matched),
                    f'  brewpy_mixture_operations<{model.cpp_type}>(m, "{model.name}");']
        for extension in (e for e in metadata if e['kind']=='density_extension'):
            content.append(f'  {extension["binder"]}<{model.cpp_type}>(m, "{model.name}");')
        if model.binding.get('record_adapter'):
            content.append(f'  brewpy_bind_records<{model.cpp_type}>(m);')
        if has_gci:
            content += [f'  using Mix = models::Mixture<{model.cpp_type}>;',
                        '  auto fusion = m.def_submodule("utils").def_submodule("fusion");',
                        f'  fusion.def("{fusion["name"]}", [](const std::vector<const Mix*>& sources, std::vector<double> weights, double threshold) {{',
                        f'    return std::make_unique<Mix>({fusion["function"]}(sources, std::move(weights), threshold));',
                        '  }, py::arg("sources"), py::arg("weights")=std::vector<double>{}, py::arg("prune_threshold")=0.);']
        content.append('}')
        files[f'bindings_model_{name}.cpp'] = '\n'.join(content) + '\n'
        if matched:
            function = f'brewpy_rfs_{name}'
            declarations.append(f'void {function}(py::module_&);')
            rfs_calls.append(f'  {function}(m);')
            files[f'bindings_rfs_{name}.cpp'] = '\n'.join([
                '#include "bindings_common.hpp"', f'void {function}(py::module_& m) {{',
                emit_rfs([model], rfs, matched), '}']) + '\n'
    files['bindings_generated.cpp'] = '\n'.join([
        '#include "bindings_common.hpp"', *declarations, 'PYBIND11_MODULE(_brewpy, m) {',
        emit_python(metadata, 'early'), emit_dynamics(dynamics), emit_clustering(clustering),
        *model_calls, *rfs_calls, emit_python(metadata, 'late'), emit_icp(icp, metadata),
        '  brewpy_bind_configuration(m);', '}']) + '\n'
    configuration = next(e for e in metadata if e['kind']=='configuration')
    files['configuration_types.hpp'] = '\n'.join([
        '#pragma once', *[f'#include "{h}"' for h in sorted(headers)],
        'namespace brewpy_configuration {', 'using namespace brew;',
        *[f'using {name} = {value};' for name, value in configuration['types'].items()],
        f'inline constexpr const char* fusion_name = "{configuration["fusion_name"]}";', '}']) + '\n'
    files['binding_coverage.json'] = json.dumps({
        'models': [m.name for m in models], 'filters': [f.name for f in filters],
        'dynamics': [d.name for d in dynamics], 'rfs': [r.name for r in rfs],
        'clustering': [c.name for c in clustering],
        'functions': [e['namespace']+'.'+e['name'] for e in metadata if e['kind'] in ('function', 'sample_cloud')],
        'classes': [e['namespace']+'.'+e['name'] for e in metadata if e['kind'] in ('class', 'enum', 'registration', 'library')],
        'precision': 'double', 'storage': 'dynamic; native fixed-state dynamics adapted',
        'plotting': 'Python; optional native plotting excluded',
    }, indent=2) + '\n'
    return files


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brew", default=str(Path(__file__).resolve().parent.parent / "brew"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", action="store_true", help="Compatibility flag; output is always split by density")
    a = ap.parse_args()
    brew_root = Path(a.brew).resolve()
    out = Path(a.out) if a.out else (Path(__file__).resolve().parent.parent / "build" / "bindings_generated.cpp")
    out.parent.mkdir(parents=True, exist_ok=True)
    files = generate_sources(brew_root)
    # Remove only this generator's previous outputs, never unrelated build files.
    manifest = out.parent / 'binding_sources.json'
    previous = json.loads(manifest.read_text()) if manifest.exists() else []
    for filename in set(previous) - set(files):
        path = out.parent / filename
        if path.parent == out.parent and path.is_file():
            path.unlink()
    for filename, code in files.items():
        path = out.parent / filename
        if not path.exists() or path.read_text(encoding="utf-8") != code:
            path.write_text(code, encoding="utf-8")
    manifest.write_text(json.dumps(list(files)), encoding="utf-8")
    print(f"[gen] generated {len(files)} files in {out.parent}")


if __name__ == "__main__":
    _main()

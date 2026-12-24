#define PYBIND11_CPP17
#ifdef PYBIND11_CPP14
#undef PYBIND11_CPP14
#endif

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wrange-loop-analysis"
#endif

#include <pybind11/pybind11.h>
#include <pybind11/embed.h>
#include <pybind11/stl_bind.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#ifdef __clang__
#pragma clang diagnostic pop
#endif

#include <misc/Image.h>
#include <misc/SpriteMap.h>

#include <misc/default_settings.h>
#include <core/default_config.h>
#include <core/TerminalProgress.h>
#include <core/TileBuffers.h>
#include <misc/GlobalSettings.h>
#include <misc/stringutils.h>
#include <file/DataLocation.h>
#include <python/PythonWrapper.h>

#include <core/DetectionTypes.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <signal.h>
#include <thread>
#include <vector>
typedef void (*sighandler_t)(int);

//#define TREX_PYTHON_DEBUG true

using namespace cmn;
namespace py = pybind11;

template<typename T>
bool CHECK_NONE(T obj) {
    return !obj.ptr() || obj.is_none();
}

namespace track {
pybind11::module numpy, TRex, _main, _json_module;
pybind11::dict* _locals = nullptr;
}

class TRexTqdm {
public:
    TRexTqdm(py::args args, py::kwargs kwargs) {
        if (args.size() > 0 && !args[0].is_none()) {
            _iterable = py::reinterpret_borrow<py::object>(args[0]);
            _iterator = py::iter(_iterable);
        }

        if (kwargs) {
            if (kwargs.contains("total") && !kwargs["total"].is_none()) {
                _total = py::cast<double>(kwargs["total"]);
                _has_total = _total > 0.0;
            }
            if (kwargs.contains("desc") && !kwargs["desc"].is_none()) {
                _desc = py::cast<std::string>(kwargs["desc"]);
            }
            if (kwargs.contains("unit") && !kwargs["unit"].is_none()) {
                _unit = py::cast<std::string>(kwargs["unit"]);
            }
            if (kwargs.contains("leave") && !kwargs["leave"].is_none()) {
                _persist = py::cast<bool>(kwargs["leave"]);
            }
            if (kwargs.contains("disable") && !kwargs["disable"].is_none()) {
                _disabled = py::cast<bool>(kwargs["disable"]);
            }
        }

        if (!_has_total && !_iterable.is_none()) {
            try {
                _total = static_cast<double>(py::len(_iterable));
                _has_total = _total > 0.0;
            } catch (py::error_already_set& e) {
                e.restore();
                PyErr_Clear();
            }
        }

        if (!_disabled) {
            render();
            _thread = std::thread([this]() {
                while (!_stop.wait_for(cmn::terminal::progress::interval())) {
                    ++_frame_index;
                    render();
                }
            });
        }
    }

    ~TRexTqdm() {
        close();
    }

    TRexTqdm(const TRexTqdm&) = delete;
    TRexTqdm& operator=(const TRexTqdm&) = delete;

    TRexTqdm& iter() {
        return *this;
    }

    py::object next() {
        if (_iterator.is_none()) {
            close();
            throw py::stop_iteration();
        }

        try {
            py::object item = _iterator.attr("__next__")();
            update(1);
            return item;
        } catch (py::error_already_set& e) {
            if (e.matches(PyExc_StopIteration)) {
                e.restore();
                PyErr_Clear();
                close();
                throw py::stop_iteration();
            }
            throw;
        }
    }

    void update(size_t n = 1) {
        if (_closed) {
            return;
        }
        std::lock_guard guard(_mutex);
        _current += static_cast<double>(n);
        if (!_disabled) {
            render_locked();
        }
    }

    void close() {
        if (_closed.exchange(true)) {
            return;
        }

        _stop.notify_all();
        if (_thread.joinable()) {
            _thread.join();
        }

        if (!_disabled) {
            std::lock_guard guard(_mutex);
            if (_persist) {
                _bar.set_postfix(build_postfix());
                _bar.mark_as_completed();
            } else {
                cmn::terminal::progress::finish_progress_bar_line();
            }
        }
    }

private:
    class StopSignal {
    public:
        template<class Rep, class Period>
        bool wait_for(const std::chrono::duration<Rep, Period>& duration) {
            std::unique_lock lock(_mutex);
            return _condition.wait_for(lock, duration, [this]() { return _stop; });
        }

        void notify_all() {
            {
                std::lock_guard lock(_mutex);
                _stop = true;
            }
            _condition.notify_all();
        }

    private:
        std::mutex _mutex;
        std::condition_variable _condition;
        bool _stop = false;
    };

    void render() {
        std::lock_guard guard(_mutex);
        render_locked();
    }

    std::string build_postfix() const {
        std::string postfix;
        if (!_desc.empty())
            postfix += cmn::terminal::progress::clean_progress_status(_desc) + " ";
        const auto unit = cmn::terminal::progress::clean_progress_status(_unit);
        char buf[64];
        if (_has_total)
            std::snprintf(buf, sizeof(buf), "%.0f/%.0f %s", _current, _total, unit.c_str());
        else
            std::snprintf(buf, sizeof(buf), "%.0f %s", _current, unit.c_str());
        postfix += buf;
        return postfix;
    }

    void render_locked() {
        _bar.set_postfix(build_postfix());
        _bar.set_spinner_index(_frame_index.load());
        _bar.set_progress(_has_total
            ? std::min(100.0, std::max(0.0, _current / _total * 100.0))
            : 0.0);
    }

    py::object _iterable = py::none();
    py::object _iterator = py::none();
    std::string _desc;
    std::string _unit = "it";
    double _current = 0.0;
    double _total = 0.0;
    bool _has_total = false;
    bool _persist = true;
    bool _disabled = false;
    std::atomic_bool _closed = false;
    std::atomic_size_t _frame_index = 0;
    std::mutex _mutex;
    StopSignal _stop;
    cmn::terminal::progress::ProgressBar _bar{cmn::terminal::progress::ProgressBarConfig{}};
    std::thread _thread;
};

namespace pybind11 {
    namespace detail {
        template<> struct type_caster<cmn::blob::ObjectClass_t>
            : map_caster<cmn::blob::ObjectClass_t, uint16_t, std::string> {};

        /*template<> struct type_caster<cmn::Image::Ptr>
        {
        public:

            PYBIND11_TYPE_CASTER(cmn::Image::Ptr, _("Image::Ptr"));

            // Conversion part 1 (Python -> C++)
            bool load(py::handle , bool )
            {
                return false;
            }

            //Conversion part 2 (C++ -> Python)
            static py::handle cast(const cmn::Image::Ptr& src, py::return_value_policy, py::handle)
            {

                std::vector<size_t> shape{ src->rows, src->cols, src->dims };
                std::vector<size_t> strides{
                    sizeof(uint8_t) * src->dims * src->cols,
                    sizeof(uint8_t) * src->dims,
                    sizeof(uint8_t)
                };

                return py::buffer_info(
                   src->data(),
                   sizeof(uint8_t),
                   py::format_descriptor<uint8_t>::format(),
                   3,
                   { src->rows, src->cols, src->dims },
                   {
                       sizeof(uint8_t) * src->dims * src->cols,
                       sizeof(uint8_t) * src->dims,
                       sizeof(uint8_t)
                   }
                );
                py::array a(std::move(shape), std::move(strides), src->data());
                return a.release();
            }
            
            static py::handle cast(const cmn::Image::Ptr& src, py::return_value_policy , py::handle )
            {

                std::vector<size_t> shape{ src->rows, src->cols, src->dims };
                std::vector<size_t> strides{
                    sizeof(uint8_t) * src->dims * src->cols,
                    sizeof(uint8_t) * src->dims,
                    sizeof(uint8_t)
                };

                py::array a(std::move(shape), std::move(strides), src->data());
                return a.release();
            }
        };*/
    
        template<> struct type_caster<cmn::Image::Ptr>
        {
        public:

            PYBIND11_TYPE_CASTER(cmn::Image::Ptr, _("Image::Ptr"));

            // Conversion part 1 (Python -> C++)
            bool load(py::handle, bool)
            {
                return false;
            }

            //Conversion part 2 (C++ -> Python)
            static py::handle cast(const cmn::Image::Ptr& src, py::return_value_policy, py::handle)
            {

                std::vector<size_t> shape{ src->rows, src->cols, src->dims };
                std::vector<size_t> strides{
                    sizeof(uint8_t) * src->dims * src->cols,
                    sizeof(uint8_t) * src->dims,
                    sizeof(uint8_t)
                };

                py::array a(std::move(shape), std::move(strides), src->data());
                return a.release();
            }
        };

        template<> struct type_caster<cmn::Image::SPtr>
        {
        public:

            PYBIND11_TYPE_CASTER(cmn::Image::SPtr, _("Image::SPtr"));

            // Conversion part 1 (Python -> C++)
            bool load(py::handle, bool)
            {
                return false;
            }

            //Conversion part 2 (C++ -> Python)
            static py::handle cast(const cmn::Image::SPtr& src, py::return_value_policy, py::handle)
            {
                // keep the C++ shared_ptr alive as long as the array exists
                auto base = py::capsule(new cmn::Image::SPtr(src), [](void* p){
                    delete static_cast<cmn::Image::SPtr*>(p); // drops refcount
                });

                std::vector<size_t> shape{ src->rows, src->cols, src->dims };
                std::vector<size_t> strides{
                    sizeof(uint8_t) * src->dims * src->cols,
                    sizeof(uint8_t) * src->dims,
                    sizeof(uint8_t)
                };

                py::array_t<uint8_t> a{
                    shape,
                    strides,
                    src->data(),
                    base
                };
                
                return a.release();
            }
        };
    
    }
} // namespace pybind11::detail

/*#ifdef MESSAGE_TYPE
    #undef MESSAGE_TYPE
#endif
#define MESSAGE_TYPE(NAME, TYPE, FORCE_CALLBACK, COLOR, PREFIX) \
void NAME(const char *cmd, ...) { \
    va_list args; \
    va_start(args, cmd); \
    \
    std::string str;\
    DEBUG::ParseFormatString(str, cmd, args); \
    DEBUG::StatusMsg msg(DEBUG::DEBUG_TYPE::TYPE, str.c_str(), -1, NULL); \
    msg.color = DEBUG::CONSOLE_COLORS::COLOR; \
    msg.prefix = PREFIX; \
    msg.force_callback = false; \
    DEBUG::ParseStatusMessage(&msg); \
    \
    va_end(args); \
}

MESSAGE_TYPE(PythonLog, TYPE_INFO, false, CYAN, "python");
MESSAGE_TYPE(PythonWarn, TYPE_WARNING, false, YELLOW, "python");*/

std::function<void(const std::string&, const cv::Mat&)> _mat_display = [](auto&, auto&) { };
std::function<void()> _destroy_all_windows = []() {};
std::function<void(const std::string&)> _display_runtime_warning = [](const std::string& message) {
    FormatWarning(message);
};

#include "GPURecognition.h"
#include <pybind11/stl.h>
#include <core/SoftException.h>

#include <misc/Timer.h>
#include <file/DataLocation.h>

namespace track::detect {
    namespace py = pybind11;

    py::list cast_prompt_list(const track::detect::Sam3PromptList& prompt_list) {
        return py::cast(static_cast<const track::detect::Sam3PromptList::base_t&>(prompt_list));
    }

    template<typename T>
    std::vector<T> move_array(py::array_t<T, py::array::c_style | py::array::forcecast> input) {
        // Get buffer info and pointer
        py::buffer_info buf_info = input.request();
        T* ptr = static_cast<T*>(buf_info.ptr);

        // Calculate the size of the array
        std::size_t size = static_cast<std::size_t>(buf_info.size);
        return std::vector<T>(ptr, ptr + size);

        // Transfer ownership to a std::shared_ptr with a custom deleter
        /*std::shared_ptr<std::vector<T>> result(new std::vector<T>(ptr, ptr + size), [input](std::vector<T>* vec) mutable {
            // When the std::shared_ptr is deleted, we release the Python buffer
            input.release();
            delete vec;
        });

        // Return the shared pointer
        return result;*/
    }

    class Mask {
    public:
        MaskData data;

    public:
        Mask(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> mask) {
            py::buffer_info buf_info = mask.request();
            if(buf_info.ndim != 2) {
                throw std::invalid_argument(
                    "Detection masks must be two-dimensional arrays.");
            }
            int rows = narrow_cast<int>(buf_info.shape[0]);
            int cols = narrow_cast<int>(buf_info.shape[1]);
            auto ptr = move_array<uint8_t>(mask);
            data = MaskData{
                std::move(ptr),
                rows,
                cols
            };
        }
    };

class KeypointArray {
public:
    KeypointData data;

public:
    KeypointArray(py::array_t<float, py::array::c_style | py::array::forcecast> keypoint) {
        py::buffer_info buf_info = keypoint.request();
        if(buf_info.size == 0)
            return;
        if(buf_info.ndim != 3 || (buf_info.shape[2] != 2 && buf_info.shape[2] != Bone::dimensions))
            throw InvalidArgumentException("Expected keypoints shaped [objects, joints, 2 or 3] with x, y and optional confidence.");

        std::vector<Bone> bones(size_t(buf_info.size / buf_info.shape[2]));
        if(buf_info.shape[2] == Bone::dimensions) {
            std::memcpy(bones.data(), buf_info.ptr, bones.size() * sizeof(Bone));
        } else {
            const auto* xy = static_cast<const char*>(buf_info.ptr);
            for(auto& bone : bones) {
                std::memcpy(&bone, xy, 2u * sizeof(float));
                bone.conf = bone.valid() ? 1.f : 0.f;
                xy += 2u * sizeof(float);
            }
        }
        data = KeypointData{std::move(bones), size_t(buf_info.shape[1])};
    }
};

    std::vector<MaskData> transfer_masks(py::list masks) {
        std::vector<MaskData> result;
        result.reserve(masks.size());

        for (py::handle h : masks) {
            auto mask = h.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
            result.emplace_back(std::move(Mask(mask).data));
        }
        return result;
    }

    std::optional<MaskData> transfer_semantic_mask(py::object semantic_mask) {
        if(CHECK_NONE(semantic_mask))
            return std::nullopt;

        const auto input = semantic_mask.cast<py::array>();
        const auto input_info = input.request();
        if(input_info.ndim != 2) {
            throw std::invalid_argument(
                "A semantic mask must be a two-dimensional class-ID array.");
        }
        if(input_info.itemsize != sizeof(uint8_t)
           || input_info.format != py::format_descriptor<uint8_t>::format())
        {
            throw std::invalid_argument(
                "Semantic class IDs must be validated and provided as uint8 values in [0, 255].");
        }

        auto mask = semantic_mask.cast<
            py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
        return std::move(Mask(mask).data);
    }

std::vector<KeypointData> transfer_keypoints(py::list keypoints) {
    std::vector<KeypointData> result;
    result.reserve(keypoints.size());

    for (py::handle h : keypoints) {
        py::array_t<float, py::array::c_style | py::array::forcecast> keypoint = h.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        result.emplace_back(std::move(KeypointArray(keypoint).data));
    }
    return result;
}

py::tuple tile_affine_arrays(const std::vector<track::TileGeometry>& geometries)
{
    const auto affines = track::tile_to_source_affines(geometries);
    const std::array<py::ssize_t, 2> shape{
        static_cast<py::ssize_t>(affines.size()),
        py::ssize_t(2)
    };
    py::array_t<float> scales(shape);
    py::array_t<float> offsets(shape);
    auto scales_data = scales.mutable_unchecked<2>();
    auto offsets_data = offsets.mutable_unchecked<2>();

    for(py::ssize_t i = 0; i < static_cast<py::ssize_t>(affines.size()); ++i) {
        scales_data(i, 0) = affines.at(size_t(i)).scale.x;
        scales_data(i, 1) = affines.at(size_t(i)).scale.y;
        offsets_data(i, 0) = affines.at(size_t(i)).tile_offset.x;
        offsets_data(i, 1) = affines.at(size_t(i)).tile_offset.y;
    }

    return py::make_tuple(std::move(scales), std::move(offsets));
}

}

using namespace track::detect;

#ifdef __EMSCRIPTEN__
#include <wasm_torch_runtime/runtime.h>
#endif

PYBIND11_EMBEDDED_MODULE(TRex, m) {
    namespace py = pybind11;
    using namespace track::detect;

    py::class_<TRexTqdm>(m, "tqdm")
        .def(py::init([](py::args args, py::kwargs kwargs) {
            return std::make_unique<TRexTqdm>(args, kwargs);
        }))
        .def("update", &TRexTqdm::update, py::arg("n") = 1)
        .def("close", &TRexTqdm::close)
        .def("__iter__", &TRexTqdm::iter, py::return_value_policy::reference_internal)
        .def("__next__", &TRexTqdm::next)
        .def("__enter__", &TRexTqdm::iter, py::return_value_policy::reference_internal)
        .def("__exit__", [](TRexTqdm& self, py::object, py::object, py::object) {
            self.close();
            return false;
        });

    py::enum_<track::detect::ModelTaskType>(m, "ModelTaskType")
        .value("detect", track::detect::ModelTaskType::detect)
        .value("region", track::detect::ModelTaskType::region)
        .export_values();
    py::enum_<track::detect::ObjectDetectionFormat::data::values>(m, "ObjectDetectionFormat")
        .value("none", track::detect::ObjectDetectionFormat::none)
        .value("boxes", track::detect::ObjectDetectionFormat::boxes)
        .value("masks", track::detect::ObjectDetectionFormat::masks)
        .value("poses", track::detect::ObjectDetectionFormat::poses)
        .value("obb", track::detect::ObjectDetectionFormat::obb)
        .value("points", track::detect::ObjectDetectionFormat::points)
        .export_values();

    py::class_<DetectResolution>(m, "DetectResolution")
        .def(py::init<int, int>(),
            py::arg("width"),
            py::arg("height"))
        .def(py::init(
           [](std::pair<uint16_t, uint16_t> pair) {
               return DetectResolution{pair.first, pair.second};
           }),
           py::arg("size"))
        .def_readonly("width", &DetectResolution::width)
        .def_readonly("height", &DetectResolution::height)
        .def("__repr__", &DetectResolution::toStr)
        .def("__str__", &DetectResolution::toStr)
        .def_static("class_name", []() { return std::string(DetectResolution::class_name()); });
    
    py::class_<KeypointFormat>(m, "KeypointFormat")
        .def(py::init<uint8_t, uint8_t>(),
            py::arg("n_points"),
            py::arg("n_dims"))
        .def_readonly("n_points", &KeypointFormat::n_points)
        .def_readonly("n_dims", &KeypointFormat::n_dims)
        .def("__repr__", &KeypointFormat::toStr)
        .def("__str__", &KeypointFormat::toStr)
        .def_static("class_name", []() { return std::string(KeypointFormat::class_name()); });
    
    py::class_<ModelConfig>(m, "ModelConfig")
        .def(py::init<ModelTaskType, bool, std::string, DetectResolution, ObjectDetectionFormat::data::values, std::optional<KeypointFormat>, bool, bool
             >(),
            py::arg("task"),
            py::arg("use_tracking"),
            py::arg("model_path"),
            py::arg("trained_resolution") = DetectResolution{},
            py::arg("output") = ObjectDetectionFormat::data::values::none,
            py::arg("keypoints") = std::optional<KeypointFormat>{},
            py::arg("requires_exact_input_size") = false,
            py::arg("try_optimize") = false)
        .def_readwrite("task", &ModelConfig::task)
        .def_readonly("use_tracking", &ModelConfig::use_tracking)
        .def_readonly("try_optimize", &ModelConfig::try_optimize)
        .def_readonly("model_path", &ModelConfig::model_path)
        .def_readwrite("trained_resolution", &ModelConfig::trained_resolution)
        .def_readwrite("classes", &ModelConfig::classes)
        .def_readwrite("output_format", &ModelConfig::output_format)
        .def_readwrite("keypoint_format", &ModelConfig::keypoint_format)
        .def_readwrite("requires_exact_input_size", &ModelConfig::requires_exact_input_size)
        .def_readwrite("resize_step", &ModelConfig::resize_step)
        .def("__repr__", &ModelConfig::toStr)
        .def("__str__", &ModelConfig::toStr)
        .def_static("class_name", []() { return std::string(ModelConfig::class_name()); });


    py::class_<Rect>(m, "Rect")
        .def("__repr__", [](const Rect& v) -> std::string {
            return v.toStr();
        })
        .def_readonly("x0", &Rect::x0)
        .def_readonly("y0", &Rect::y0)
        .def_readonly("x1", &Rect::x1)
        .def_readonly("y1", &Rect::y1);

    py::class_<Row>(m, "Row")
        .def("__repr__", [](const Row& v) -> std::string {
            return v.toStr();
        })
        .def_readonly("box", &Row::box)
        .def_readonly("clid", &Row::clid)
        .def_readonly("conf", &Row::conf);
    
    py::class_<Bone>(m, "Bone")
        .def("__repr__", [](const Bone& v) -> std::string {
            return v.toStr();
        })
        .def_readonly("x", &Bone::x)
        .def_readonly("y", &Bone::y)
        .def_readonly("conf", &Bone::conf)
        .def_property_readonly("visible", [](const Bone& b) {
            return b.is_visible(READ_SETTING(detect_keypoint_threshold, Float2_t));
        });
    
    py::class_<Keypoint>(m, "Keypoint")
        .def("__repr__", [](const Keypoint& v) -> std::string {
            return v.toStr();
        })
        .def_readonly("bones", &Keypoint::bones);

    py::class_<Boxes>(m, "Boxes")
        .def(py::init([](py::array_t<float, py::array::c_style | py::array::forcecast> boxes_and_scores) -> Boxes {
            auto ptr = move_array<float>(boxes_and_scores);
            return Boxes{
                std::move(ptr),
                size_t(boxes_and_scores.request().size)
            };
        }))
        .def("__repr__", [](const track::detect::Boxes& boxes) -> std::string {
            return boxes.toStr();
        })
        .def("row", &Boxes::row, py::return_value_policy::reference_internal)
        .def("num_rows", &Boxes::num_rows);
    
    py::class_<KeypointData>(m, "KeypointData")
        .def(py::init([](py::array_t<float, py::array::c_style | py::array::forcecast> xy_and_scores) -> KeypointData {
            return KeypointArray(xy_and_scores).data;
        }))
        .def("__repr__", [](const track::detect::KeypointData& keypoint) -> std::string {
            return keypoint.toStr();
        })
        .def("at", &KeypointData::operator[], py::return_value_policy::reference_internal)
        .def("num_bones", &KeypointData::num_bones);
    py::class_<ObbData>(m, "ObbData")
        .def(py::init([](py::array_t<float, py::array::c_style | py::array::forcecast> icxywhr) -> ObbData {
            return ObbData(move_array<float>(icxywhr));
        }))
        .def("__repr__", [](const track::detect::ObbData& obb) -> std::string {
            return obb.toStr();
        })
        .def("at", &ObbData::operator[], py::return_value_policy::reference_internal)
        .def("size", &ObbData::size);
    
    py::class_<PointData>(m, "PointData")
        .def(py::init([](py::array_t<float, py::array::c_style | py::array::forcecast> icxyr) -> PointData {
            return PointData(move_array<float>(icxyr));
        }))
        .def("__repr__", [](const track::detect::PointData& points) -> std::string {
            return points.toStr();
        })
        .def("at", &PointData::operator[], py::return_value_policy::reference_internal)
        .def("size", &PointData::size);

    py::class_<track::detect::Result>(m, "Result")
        .def(py::init([](int index,
                         track::detect::Boxes boxes_and_scores,
                         py::list masks, track::detect::KeypointData keypoints, track::detect::ObbData obb,
                             track::detect::PointData points, py::object semantic_mask)
                -> Result
            {
                auto _masks = transfer_masks(masks);
                return track::detect::Result {
                    index,
                    std::move(boxes_and_scores),
                    std::move(_masks),
                    std::move(keypoints),
                    std::move(obb),
                    std::move(points),
                    transfer_semantic_mask(std::move(semantic_mask))
                };
            }),
            py::arg("index"),
            py::arg("boxes_and_scores"),
            py::arg("masks"),
            py::arg("keypoints"),
            py::arg("obb"),
            py::arg("points"),
            py::arg("semantic_mask") = py::none()
        )
        .def("__repr__", [](const track::detect::Result& result) -> std::string {
            return result.toStr();
        })
        .def("index", &Result::index)
        .def("boxes_and_scores", &Result::boxes, py::return_value_policy::reference_internal)
        .def("masks", &Result::masks)
        .def("keypoints", &Result::keypoints)
        .def("obbdata", &Result::obbdata);

    py::class_<cmn::Vec2>(m, "Vec2")
        .def(py::init<>())
        .def("__repr__", [](const cmn::Vec2& v) -> std::string {
            return v.toStr();
        })
        .def_readwrite("x", &cmn::Vec2::x)
        .def_readwrite("y", &cmn::Vec2::y);

    py::class_<cmn::file::Path>(m, "Path")
        .def(py::init<std::string>())
        .def("__repr__", [](const cmn::file::Path& v) -> std::string {
            return v.toStr();
        })
        .def("str", &cmn::file::Path::str)
        .def("exists", &cmn::file::Path::exists);
    
    using namespace track::vi;
    m.attr("visual_identification_versions") = py::cast(default_config::visual_identification_version_t::names);
    py::class_<VIWeights>(m, "VIWeights")
        .def(py::init([](std::string path, std::optional<double> uniqueness, bool loaded, std::string status, std::optional<uint64_t> modified, std::optional<DetectResolution> resolution, std::optional<uint8_t> classes, std::string model_type,
                         std::map<std::string, std::string> training_settings)
        {
            return VIWeights{
                ._path = path,
                ._uniqueness = uniqueness,
                ._loaded = loaded,
                ._status = status == "FINISHED"
                    ? VIWeights::Status::FINISHED
                    : (status == "PROGRESS"
                        ? VIWeights::Status::PROGRESS
                        : VIWeights::Status::NONE),
                ._modified = modified,
                ._resolution = resolution,
                ._num_classes = classes,
                ._model_type = std::move(model_type),
                ._training_settings = std::move(training_settings)
            };
        }), py::arg("path"), py::arg("uniqueness"), py::arg("loaded"), py::arg("status"), py::arg("modified"), py::arg("resolution"), py::arg("classes"), py::arg("model_type") = "",
            py::arg("training_settings") = std::map<std::string, std::string>{})
        .def("__repr__", [](const VIWeights& v) -> std::string {
            return v.toStr();
        })
        .def_readwrite("path", &VIWeights::_path)
        .def_readwrite("uniqueness", &VIWeights::_uniqueness)
        .def_readwrite("loaded", &VIWeights::_loaded)
        .def_readwrite("modified", &VIWeights::_modified)
        .def_readwrite("resolution", &VIWeights::_resolution)
        .def_readwrite("classes", &VIWeights::_num_classes)
        .def("to_json", [](const VIWeights& v) -> py::object {
            return track::_json_module.attr("loads")(v.toStr());
        })
        .def("to_string", &VIWeights::toStr);

    py::class_<track::SourceRect>(m, "SourceRect")
        .def(py::init<float, float, float, float>())
        .def_property_readonly("x", [](const track::SourceRect& v) { return v.x; })
        .def_property_readonly("y", [](const track::SourceRect& v) { return v.y; })
        .def_property_readonly("width", [](const track::SourceRect& v) { return v.width; })
        .def_property_readonly("height", [](const track::SourceRect& v) { return v.height; });

    py::class_<track::TileRect>(m, "TileRect")
        .def(py::init<float, float, float, float>())
        .def_property_readonly("x", [](const track::TileRect& v) { return v.x; })
        .def_property_readonly("y", [](const track::TileRect& v) { return v.y; })
        .def_property_readonly("width", [](const track::TileRect& v) { return v.width; })
        .def_property_readonly("height", [](const track::TileRect& v) { return v.height; });

    py::class_<track::TileGeometry>(m, "TileGeometry")
        .def_readonly("source_region", &track::TileGeometry::source_region)
        .def_readonly("tile_content", &track::TileGeometry::tile_content)
        .def("scale", &track::TileGeometry::source_scale)
        .def("offset", &track::TileGeometry::tile_offset_for_affine)
        .def_property_readonly("source_x", [](const track::TileGeometry& v) { return v.source_region.x; })
        .def_property_readonly("source_y", [](const track::TileGeometry& v) { return v.source_region.y; })
        .def_property_readonly("source_width", [](const track::TileGeometry& v) { return v.source_region.width; })
        .def_property_readonly("source_height", [](const track::TileGeometry& v) { return v.source_region.height; })
        .def_property_readonly("tile_x", [](const track::TileGeometry& v) { return v.tile_content.x; })
        .def_property_readonly("tile_y", [](const track::TileGeometry& v) { return v.tile_content.y; })
        .def_property_readonly("tile_width", [](const track::TileGeometry& v) { return v.tile_content.width; })
        .def_property_readonly("tile_height", [](const track::TileGeometry& v) { return v.tile_content.height; });

    m.def("tile_affines", &tile_affine_arrays, py::arg("geometries"));

    py::class_<YoloImage>(m, "YoloImage")
        .def_property_readonly("pixels", [](py::object self) {
            const auto& image = *self.cast<const YoloImage&>().image;
            py::array_t<uint8_t> pixels({image.rows, image.cols, image.dims}, image.data(), self);
            pixels.attr("setflags")(false);
            return pixels;
        })
        .def_property_readonly("w", [](const YoloImage& tile) { return tile.image->cols; })
        .def_property_readonly("h", [](const YoloImage& tile) { return tile.image->rows; })
        .def_property_readonly("channels", [](const YoloImage& tile) { return tile.image->dims; })
        .def_readonly("orig_id", &YoloImage::orig_id)
        .def_readonly("geometry", &YoloImage::geometry);

    py::class_<YoloInput, std::shared_ptr<YoloInput>>(m, "YoloInput")
        .def("__repr__", [](const YoloInput& v) -> std::string {
            return v.toStr();
        })
        .def("images", &track::detect::YoloInput::images, py::return_value_policy::reference_internal);

    py::enum_<track::detect::Sam3PromptType>(m, "Sam3PromptType")
        .value("none", track::detect::Sam3PromptType::none)
        .value("text", track::detect::Sam3PromptType::text)
        .value("boxes", track::detect::Sam3PromptType::boxes)
        .value("points", track::detect::Sam3PromptType::points);

    py::class_<track::detect::Sam3PromptPayload>(m, "Sam3PromptPayload")
        .def(py::init<>())
        .def(py::init([](std::string text) {
            track::detect::Sam3PromptPayload payload;
            payload.value = std::move(text);
            return payload;
        }))
        .def(py::init([](std::vector<cmn::Vec2> points) {
            track::detect::Sam3PromptPayload payload;
            payload.value = std::move(points);
            return payload;
        }))
        .def(py::init([](std::vector<cmn::Bounds> boxes) {
            track::detect::Sam3PromptPayload payload;
            payload.value = std::move(boxes);
            return payload;
        }))
        .def("__repr__", [](const track::detect::Sam3PromptPayload& v) -> std::string {
            return v.toStr();
        })
        .def_property_readonly("type", [](const track::detect::Sam3PromptPayload& v) {
            return v.type();
        })
        .def_property_readonly("text", [](const track::detect::Sam3PromptPayload& v) -> std::string {
            if(std::holds_alternative<std::string>(v.value)) {
                return v.text();
            }
            return {};
        })
        .def_property_readonly("points", [](const track::detect::Sam3PromptPayload& v) -> std::vector<cmn::Vec2> {
            if(std::holds_alternative<std::vector<cmn::Vec2>>(v.value)) {
                return v.points();
            }
            return {};
        })
        .def_property_readonly("boxes", [](const track::detect::Sam3PromptPayload& v) -> py::list {
            py::list result;
            if(std::holds_alternative<std::vector<cmn::Bounds>>(v.value)) {
                for(const auto& box : v.boxes()) {
                    result.append(py::make_tuple(
                        box.x,
                        box.y,
                        box.x + box.width,
                        box.y + box.height
                    ));
                }
            }
            return result;
        });

    py::class_<track::detect::Sam3Input>(m, "Sam3Input")
        .def("__repr__", [](const track::detect::Sam3Input& v) -> std::string {
            return v.toStr();
        })
        .def("base", &track::detect::Sam3Input::base, py::return_value_policy::reference_internal)
        .def("prompts_per_image", [](const track::detect::Sam3Input& self) -> py::list {
            py::list result;
            for(const auto& prompt_list : self.prompts_per_image()) {
                result.append(cast_prompt_list(prompt_list));
            }
            return result;
        });

    m.def("log", [](std::string text, bool strip_markup) {
        if(strip_markup)
            text = utils::strip_html(text);
        Print(fmt::clr<FormatColor::DARK_GRAY>("[py] "), text.c_str());
    }, py::arg("text"), py::kw_only(), py::arg("strip_markup") = false);
    m.def("log", [](std::string filename, int line, std::string text) {
        Print(fmt::clr<FormatColor::DARK_GRAY>("[" + (std::string)file::Path(filename).filename() + ":"+Meta::toStr(line) + "] "), text.c_str());
    });

    auto choose_backend = []() -> std::string {
        using namespace default_config;

        auto torch = py::module::import("torch");
#ifdef __EMSCRIPTEN__
        if (py::hasattr(torch, "webgpu") && torch.attr("webgpu").attr("is_available")().cast<bool>())
            return "webgpu";
        return "cpu";
#else
        bool is_cuda_available = torch.attr("cuda").attr("is_available")().cast<bool>();
        std::string backend;

        if (is_cuda_available)
            backend = "cuda";
        // torch.backends.mps.is_available()
        else if (torch.attr("backends").attr("mps").attr("is_available")().cast<bool>())
            backend = "mps";
        else
            backend = "cpu";
        
        return backend;
#endif
    };
    
    m.def("choose_backend", choose_backend);

    m.def("choose_device", [choose_backend]() -> std::string {
        using namespace default_config;

        std::string device;
        auto device_from_settings = GlobalSettings::read_value<default_config::gpu_torch_device_t::Class>("gpu_torch_device");
        if (not device_from_settings
            || *device_from_settings == gpu_torch_device_t::automatic)
        {
            device = "";
        } else {
            auto device_index = GlobalSettings::read_value<int>("gpu_torch_device_index");
            if (*device_from_settings == gpu_torch_device_t::webgpu) {
                auto torch = py::module::import("torch");
                if (not py::hasattr(torch, "webgpu"))
                    throw SoftException("WebGPU requires a WebGPU-enabled browser build of TRex.");
                if (device_index && *device_index > 0)
                    throw SoftException("Only WebGPU device index 0 is available.");
                torch.attr("webgpu").attr("_lazy_init")();
            }
            if (device_index && *device_index >= 0)
                device = device_from_settings->toStr() + ":" + Meta::toStr(*device_index);
            else
                device = device_from_settings->toStr();
            
            Print("Using device ", device, " from settings.");
        }
        
        if(device.empty())
            device = choose_backend();

        //auto torch = py::module::import("torch");
        //auto device_obj = torch.attr("device")(device);
        return device;
    });

    m.def("warn", [](std::string text) {
        py::module inspect_mod = py::module::import("inspect");
        py::list frames = inspect_mod.attr("stack")();
        py::object calling_frame = frames[0];
        py::str filename_py = calling_frame.attr("filename");
        py::int_ line_no_py = calling_frame.attr("lineno");
        auto filename = filename_py.cast<std::string>();
        auto line_no = line_no_py.cast<uint32_t>();
        
        FormatWarning(fmt::clr<FormatColor::DARK_GRAY>("[py "), fmt::clr<FormatColor::DARK_YELLOW>(no_quotes(filename)), fmt::clr<FormatColor::DARK_GRAY>(":"), fmt::clr<FormatColor::GREEN>(Meta::toStr(line_no)), fmt::clr<FormatColor::DARK_GRAY>("] "), text.c_str());
    });

    m.def("show_runtime_warning", [](std::string text) {
        _display_runtime_warning(text);
    });

    m.def("video_size", []() -> pybind11::dict {
        using namespace pybind11::literals;
        
        pybind11::dict d;
        
        auto size = GlobalSettings::read_value_with_default("video_size", cmn::Size2{1, 1});
        d["width"] = size.width;
        d["height"] = size.height;
        
        return d;
    });

    m.def("setting", [](const std::string& name) -> py::object {
        using namespace pybind11::literals;
        auto& value = GlobalSettings::read_value<cmn::NoType>(name).get();
        auto json = value.to_json();
        if(json.is_string())
            return py::str(json.get_string());
        if(json.is_number())
            return py::float_(json.get_number());
        if(json.is_boolean())
            return py::bool_(json.get_boolean());
        if(json.is_null())
            return py::none();
        return py::str(value.valueString());
    });

    m.def("setting", [](const std::string& name, const std::string& value) {
        using namespace pybind11::literals;
        
        try {
            constexpr auto accessLevel = default_config::AccessLevelType::PUBLIC;
            if (!GlobalSettings::has_access(name, accessLevel))
                FormatError("User cannot write setting ", name, " (AccessLevel::", GlobalSettings::access_level(name).name(), ").");
            else {
                GlobalSettings::write([&](Configuration& config){
                    if (config.values.has(name)) {
                        config.values[name].get().set_value_from_string(value);
                    }
                    else
                        FormatError("Setting ", name, " unknown.");
                });
            }
        }
        catch (...) {
            FormatExcept("Failed to set setting ", name, " to ", value, ".");
        }
        });

    m.def("imshow", [](std::string name, pybind11::buffer b) {
#if CMN_WITH_IMGUI_INSTALLED
        namespace py = pybind11;
        
        /* Request a buffer descriptor from Python */
        py::buffer_info info = b.request();

        /* Some sanity checks ... */
        if (info.format != py::format_descriptor<uint8_t>::format())
            throw std::runtime_error("Incompatible format: expected a uint8_t array!");

        if (info.ndim != 3 && info.ndim != 2)
            throw std::runtime_error("Incompatible buffer dimension!");

        if (not BOOL_SETTING(nowindow))
        {
            auto map = cv::Mat((int)info.shape[0], (int)info.shape[1], (int)CV_8UC(info.ndim == 2 ? 1 : info.shape[2]), static_cast<uint8_t*>(info.ptr));
            _mat_display(name, map);
            //tf::imshow(name, map);
        }
#endif
    }, pybind11::arg().none(), pybind11::arg().noconvert());

    m.def("destroyAllWindows", []() {
#if CMN_WITH_IMGUI_INSTALLED
        namespace py = pybind11;

        if (not BOOL_SETTING(nowindow))
        {
            _destroy_all_windows();
        }
#endif
    });

    py::bind_vector<std::vector<cmn::Image::Ptr>>(m, "ImageVector", "Vector of images");
    py::bind_vector<std::vector<float>>(m, "FloatVector", "Float vector");
    py::bind_vector<std::vector<std::string>>(m, "StringVector", "String vector");
    py::bind_vector<std::vector<long_t>>(m, "LongVector", "Long vector");
    py::bind_vector<std::vector<uchar>>(m, "UcharVector", "Uchar vector");
}

namespace track {
namespace py = pybind11;

std::atomic_bool& initialized() {
    static std::atomic_bool _python_initialized = false;
    return _python_initialized;
}
std::atomic_bool& initializing() {
    static std::atomic_bool _python_initializing = false;
    return _python_initializing;
}
std::atomic_bool& python_gpu_initialized() {
    static std::atomic_bool _python_gpu_initialized = false;
    return _python_gpu_initialized;
}
std::atomic_int& python_major_version() {
    static std::atomic_int _python_major_version = 0;
    return _python_major_version;
}
std::atomic_int& python_minor_version() {
    static std::atomic_int _python_minor_version = 0;
    return _python_minor_version;
}
std::atomic_int& python_uses_gpu() {
    static std::atomic_int _python_uses_gpu = false;
    return _python_uses_gpu;
}

std::string& python_init_error() {
    static std::string _python_init_error = "";
    return _python_init_error;
}
std::string& python_gpu_name() {
    static std::string _python_gpu_name;
    return _python_gpu_name;
}

py::dict json_to_pydict(const glz::generic& j);

std::mutex module_mutex;
std::map<std::string, std::string> _module_contents;
std::map<std::string, pybind11::module> _modules;

std::shared_mutex initialize_mutex;
std::thread::id _saved_id;
std::unique_ptr<py::scoped_interpreter> _interpreter;

void PythonIntegration::set_settings(GlobalSettings* obj, file::DataLocation* instance, void *python_wrapper, void* tile_buffers) {
    GlobalSettings::set_instance(obj);
    file::DataLocation::set_instance(instance);
    Python::set_instance(python_wrapper);
    buffers::TileBuffers::set(static_cast<buffers::TileBuffers::Buffers_t*>(tile_buffers));
    //thread_print("setting settings instance to ", hex(obj));
}

template<typename T>
void set_function_internal(const char* name_, T&& f, const std::string& m);

void PythonIntegration::set_display_function(std::function<void(const std::string&, const cv::Mat&)> fn, std::function<void()> destroy_all_windows) {
    _mat_display = fn;
    _destroy_all_windows = destroy_all_windows;
}

void PythonIntegration::set_runtime_warning_function(
    std::function<void(const std::string&)> display_runtime_warning
) {
    _display_runtime_warning = display_runtime_warning
        ? std::move(display_runtime_warning)
        : [](const std::string& message) { FormatWarning(message); };
}

void PythonIntegration::init() {
    struct SignalRestorer {
#if !defined(WIN32)
        PyOS_sighandler_t handler = PyOS_getsig(SIGINT);
        
        ~SignalRestorer() {
#ifndef NDEBUG
            Print("* handler ", hex(handler), " vs ", PyOS_getsig(SIGINT));
#endif
            PyOS_setsig(SIGINT, handler);
        }
#else
        ~SignalRestorer() {
            // after you�ve created the interpreter�
            HMODULE hExe = GetModuleHandle(NULL);                    // or the name of the module that exports it
            auto fn = (void(*)())GetProcAddress(hExe, "RehookConsoleHandler");
            if (fn)
                fn();
        }
#endif
    } _restorer;
    
    auto fail = [](const auto& e, cmn::source_location loc = cmn::source_location::current()){
        python_init_error() = e.what();
        initializing() = false;
        FormatExcept("Python runtime error (GPURecognition:", loc.line(), "): ", e.what());
        
        initialized() = false;
        initializing() = false;
    };
    
    std::unique_lock guard(initialize_mutex);
    initialized() = false;
    initializing() = true;
    
    //! set new thread ID. we expect everything to happen from this thread now.
    _saved_id = std::this_thread::get_id();
    
    try {
#ifdef __EMSCRIPTEN__
        // Load the packaged sources with their matching caches.
        const auto trex_init = file::Path("/assets/trex_init.py");
#else
        const auto trex_init = file::DataLocation::parse("app", "trex_init.py");
#endif
        using namespace py::literals;
        
#if defined(WIN32)
        const DWORD buffSize = 65535;
        char path[buffSize] = { 0 };
        GetEnvironmentVariable("PYTHONHOME", path, buffSize);
        Print("Inherited pythonhome: ", std::string(path));
        GetEnvironmentVariable("PYTHONPATH", path, buffSize);
        Print("Inherited pythonpath: ", std::string(path));
        GetEnvironmentVariable("PATH", path, buffSize);
        Print("Inherited path: ", std::string(path));
#endif
        
        // CPython clears native audit hooks when the interpreter is finalized.
        const auto preserve_working_directory = [](const char* event, PyObject*, void*) {
            if(std::string_view(event) != "os.chdir")
                return 0;

            PyErr_SetString(PyExc_PermissionError,
                "TRex keeps its working directory at the launch directory. Use an absolute path or set cwd for a subprocess.");
            return -1;
        };
        if(not Py_IsInitialized()
           && PySys_AddAuditHook(preserve_working_directory, nullptr) != 0)
        {
            throw SoftException("Cannot install the embedded Python working-directory guard.");
        }

#if !defined(WIN32)
        // Store the old SIGINT handler for non-Windows systems
        sighandler_t old_sigint_handler = signal(SIGINT, SIG_DFL);
#endif
        
#ifdef __EMSCRIPTEN__
        Print("[py] Registering embedded modules");
        static std::once_flag register_runtime;
        std::call_once(register_runtime, []{
            if(wasm_torch_register_builtins() != 0)
                throw SoftException("Cannot register the embedded browser Python modules.");
        });
        Print("[py] Starting CPython");
        _interpreter = std::make_unique<py::scoped_interpreter>(false);
        Print("[py] CPython started");
#else
        _interpreter = std::make_unique<py::scoped_interpreter>();
#endif
#if !defined(WIN32)
        // Restore the old SIGINT handler
        signal(SIGINT, old_sigint_handler);
#endif
        
        _main = py::module::import("__main__");
        py::module_::import("sys").attr("path").attr("insert")(0, trex_init.remove_filename().str());
#ifdef __EMSCRIPTEN__
        if(wasm_torch_initialize_packages() != 0)
            throw py::error_already_set();
#endif
        _main.def("set_version", [](std::string x, bool has_gpu, std::string physical_name) {
#ifndef NDEBUG
            Print("set_version called with ",x," and ",physical_name," - ",has_gpu?"gpu":"no gpu");
#endif
            auto array = utils::split(x, ' ');
            if(array.size() > 0) {
                array = utils::split(array.front(), '.');
                if(array.size() >= 1)
                    python_major_version() = Meta::fromStr<int>((std::string)array[0]);
                if(array.size() > 1)
                    python_minor_version() = Meta::fromStr<int>((std::string)array[1]);
            }
            
            python_uses_gpu() = has_gpu;
            python_gpu_name() = physical_name;
        });
        
        TRex = _main.import("TRex");
        _json_module = _main.import("json");
        //numpy = _main.import("numpy");
        _locals = new pybind11::dict();
        Print("# imported TRex module");
        
        PythonIntegration::execute("import sys\nset_version(sys.version, False, '')", false);
        
        try {
#ifdef __APPLE__
            // this is only in here because of cpuinfo being used in YOLO>= and it calls the "python executable" of our embedded program. meaning it spawns another process of our program. not great!
            // https://github.com/ultralytics/ultralytics/blame/c20d2654e95d4d8f1a42e106118f21ddb2762115/ultralytics/utils/torch_utils.py#L55
            // and https://github.com/workhorsy/py-cpuinfo/blob/f3f0fec58335b9699b9b294267c15f516045b1fe/cpuinfo/cpuinfo.py#L2753C18-L2753C18
            try {
                py::module_::import("sys").attr("executable") = (default_config::conda_environment_path() / "bin" / "python").str();
            } catch(...) {
                // catch problems here, but the problem is likely elsewhere so we continue...
            }
#endif
#ifdef __EMSCRIPTEN__
            Print("[py] Running trex_init.py");
            const auto loader = py::module_::import("importlib.machinery").attr("SourceFileLoader")(
                "trex_init", trex_init.str());
            const auto code = loader.attr("get_code")("trex_init");
            py::module_::import("builtins").attr("exec")(code, _main.attr("__dict__"));
#else
            auto cmd = trex_init.read_file();
            py::exec(cmd);
#endif
            python_gpu_initialized() = true;
            initializing() = false;
            
        } catch(const UtilsException& ex) {
            Print("Error while executing ", trex_init,". Content: ",ex.what());
            python_init_error() = ex.what();
            fail(ex);
            //return false;
            throw;
        }
        
        initialized() = true;
        initializing() = false;
        
    } catch(const UtilsException& ex) {
        fail(ex);
        throw SoftException("Error while initializing Python: ", ex.what());
        
    } catch(py::error_already_set& e) {
        fail(e);
        throw SoftException(e.what());
    } catch(const std::exception& ex) {
        python_init_error() = "Cannot initialize interpreter: "+std::string(ex.what());
        initializing() = false;
        initialized() = false;
        throw SoftException("Cannot initialize interpreter: ", ex.what());
    }
    catch (...) {
        python_init_error() = "Cannot initialize interpreter.";
        initializing() = false;
        initialized() = false;
        throw SoftException("Cannot initialize interpreter.");
    }
}

void PythonIntegration::deinit() {
    try {
        track::numpy.release();
        track::TRex.release();
        track::_main.release();
        track::_json_module.release();

        {
            std::lock_guard<std::mutex> guard(module_mutex);
            _modules.clear();
        }

        if (_locals) {
            delete _locals;
            _locals = nullptr;
        }

    } catch(py::error_already_set &e) {
        throw SoftException("Python runtime error during clean-up: ", e.what());
    }
    
    try {
        _interpreter = nullptr;
        Print(fmt::clr<FormatColor::DARK_GRAY>("[py] "), "ended.");
        
    } catch(py::error_already_set &e) {
        throw SoftException("Python runtime error during clean-up: ", e.what());
    }
}

static py::module_ import_module_from_file(const std::string& name, const file::Path& path) {
    auto sys = py::module_::import("sys");
    auto paths = sys.attr("path");
    auto directory = py::str(path.remove_filename().str());
    if(not paths.contains(directory))
        paths.attr("insert")(1, directory);

    auto util = py::module_::import("importlib.util");
    auto spec = util.attr("spec_from_file_location")(name, path.str());
    auto modules = sys.attr("modules").cast<py::dict>();
    auto key = py::str(name);
    py::object previous;
    if(modules.contains(key))
        previous = modules[key];
    auto mod = util.attr("module_from_spec")(spec);
    modules[key] = mod;
    try {
        spec.attr("loader").attr("exec_module")(mod);
        return mod.cast<py::module_>();
    } catch(...) {
        if(previous)
            modules[key] = previous;
        else
            modules.attr("pop")(key, py::none());
        throw;
    }
}

bool PythonIntegration::has_loaded_module(const std::string &name) {
    check_correct_thread_id();
    std::unique_lock guard{module_mutex};
    if (_module_contents.contains(name) && not CHECK_NONE(_modules[name])) {
        return true;
    }
    return false;
}

bool PythonIntegration::check_module(const std::string& name,
                                     std::function<void()> unloader)
{
    check_correct_thread_id();
    
    std::unique_lock guard{module_mutex};
    bool result = false;
    
    const auto module_path = file::Path(name).add_extension("py");
    const bool from_file = module_path.is_absolute();
    const auto filename = from_file ? module_path : file::DataLocation::parse("app", module_path);

    auto c = filename.read_file();
    if (c != _module_contents[name] || CHECK_NONE(_modules[name])) {
        auto& mod = _modules[name];

        try {
            if(CHECK_NONE(mod)) {
                mod = from_file ? import_module_from_file(name, filename) : _main.import(name.c_str());
            } else if(unloader) {
                guard.unlock();
                unloader();
                guard.lock();
                if(from_file)
                    mod.attr("__spec__").attr("loader").attr("exec_module")(mod);
                else
                    mod.reload();
            }
            Print("Reloaded ",filename,".");
            result = true;
        }
        catch (pybind11::error_already_set & e) {
            if(not CHECK_NONE(mod)) {
                auto modules = py::module_::import("sys").attr("modules");
                if(modules.attr("get")(name).is(mod))
                    modules.attr("pop")(name);
                mod = py::module_{};
            }
            throw SoftException("Python runtime exception while loading ", filename, ": ", e.what());
        }

        _module_contents[name] = c;
    }

#ifdef _WIN32
    // after you�ve created the interpreter�
    HMODULE hExe = GetModuleHandle(NULL);                    // or the name of the module that exports it
    auto fn = (void(*)())GetProcAddress(hExe, "RehookConsoleHandler");
    if (fn) fn();
#endif

    return result;
}

std::optional<glz::generic> result_to_json(py::handle&& result) {
    if(CHECK_NONE(result)) {
        return std::nullopt;
    }

    auto parse_json_string = [](const std::string& str) -> glz::generic {
        glz::generic json;
        auto error = glz::read_json(json, str);
        if(error != glz::error_code::none) {
            std::string descriptive_error = glz::format_error(error, str);
            throw SoftException("Error loading JSON response:\n", no_quotes(descriptive_error));
        }
        return json;
    };

    try {
        if(result.is_none())
            return std::nullopt;

        if(py::isinstance<py::dict>(result)
           || py::isinstance<py::list>(result)
           || py::isinstance<py::bool_>(result)
           || py::isinstance<py::int_>(result)
           || py::isinstance<py::float_>(result))
        {
            auto json_mod = py::module::import("json");
            std::string dumped = py::cast<std::string>(json_mod.attr("dumps")(result));
            return parse_json_string(dumped);
        }

        if(py::isinstance<py::str>(result)) {
            std::string str = result.cast<std::string>();
            try {
                return parse_json_string(str);
            } catch(...) {
                glz::generic json = str;
                return json;
            }
        }

        auto json_mod = py::module::import("json");
        std::string dumped = py::cast<std::string>(json_mod.attr("dumps")(result));
        return parse_json_string(dumped);

    } catch(const py::error_already_set& e) {
#ifndef NDEBUG
        FormatError("Cannot convert python result to JSON: ", e.what());
#endif
    } catch(const std::exception& e) {
#ifndef NDEBUG
        FormatError("Cannot convert python result to JSON: ", e.what());
#endif
    }

    return std::nullopt;
}

std::optional<glz::generic> PythonIntegration::run(const std::string& module_name, const std::string& function, const std::string& parm) {
    check_correct_thread_id();
#ifdef TREX_PYTHON_DEBUG
    Print(fmt::clr<FormatColor::DARK_GRAY>("[py] "), "Running ",module_name.c_str(),"::",function.c_str());
#endif
    
    std::unique_lock<std::mutex> guard(module_mutex);

    try {
        py::handle module;
        
        if(!CHECK_NONE(_modules.at(module_name))) {
            if(function.empty())
                module = _modules.at(module_name);
            else
                module = _modules.at(module_name).attr(function.c_str());
        }
        
        if(!CHECK_NONE(module)) {
            guard.unlock();
            
            auto result = module(parm);
            return result_to_json(std::move(result));
            
        } else
            FormatExcept("Pointer of ",module_name,"::",function," is null.");
    }
    catch (pybind11::error_already_set & e) {
        e.restore();
        
        if (PyErr_Occurred()) {
            PyErr_PrintEx(0);
            PyErr_Clear(); // this will reset the error indicator so you can run Python code again
        }
        
        _modules.at(module_name).release();
        //_modules.at(module_name) = pybind11::none();
        throw SoftException("Python runtime exception while running ", module_name.c_str(),"::", function.c_str(),"(): ", e.what());
        
    } catch(const std::exception& e) {
        throw SoftException("Non-python error while running ", module_name.c_str(),"::", function.c_str(),"(): ", e.what());
        
    } catch(...) {
        throw SoftException("Unknown exception while running ", module_name.c_str(),"::", function.c_str(),"().");
    }
    
    return std::nullopt;
}

std::optional<glz::generic> PythonIntegration::run(const std::string& module_name, const std::string& function) {
    check_correct_thread_id();
#ifdef TREX_PYTHON_DEBUG
    Print(fmt::clr<FormatColor::DARK_GRAY>("[py] "), "Running ",module_name.c_str(),"::",function.c_str());
#endif
    
    std::unique_lock<std::mutex> guard(module_mutex);

    try {
        py::handle module;
        
        if(!CHECK_NONE(_modules.at(module_name))) {
            if(function.empty())
                module = _modules.at(module_name);
            else
                module = _modules.at(module_name).attr(function.c_str());
        }
        
        if(!CHECK_NONE(module)) {
            guard.unlock();
            auto result = module();
            return result_to_json(std::move(result));
            
        } else
            FormatExcept("Pointer of ",module_name,"::",function," is null.");
    }
    catch (pybind11::error_already_set & e) {
        e.restore();
        
        if (PyErr_Occurred()) {
            PyErr_PrintEx(0);
            PyErr_Clear(); // this will reset the error indicator so you can run Python code again
        }
        
        _modules.at(module_name).release();
        //_modules.at(module_name) = pybind11::none();
        throw SoftException("Python runtime exception while running ", module_name.c_str(),"::", function.c_str(),"(): ", e.what());
        
    } catch(const std::exception& e) {
        throw SoftException("Non-python error while running ", module_name.c_str(),"::", function.c_str(),"(): ", e.what());
        
    } catch(...) {
        throw SoftException("Unknown exception while running ", module_name.c_str(),"::", function.c_str(),"().");
    }
    
    return std::nullopt;
}

std::optional<glz::generic> PythonIntegration::run(const std::string& module_name, const std::string& function, const glz::generic& json)
{
    check_correct_thread_id();
#ifdef TREX_PYTHON_DEBUG
    Print(fmt::clr<FormatColor::DARK_GRAY>("[py] "), "Running ",module_name.c_str(),"::",function.c_str());
#endif
    
    std::unique_lock<std::mutex> guard(module_mutex);

    try {
        py::handle module;
        
        if(!CHECK_NONE(_modules.at(module_name))) {
            if(function.empty())
                module = _modules.at(module_name);
            else
                module = _modules.at(module_name).attr(function.c_str());
        }
        
        if(!CHECK_NONE(module)) {
            guard.unlock();
            
            auto result = module(json_to_pydict(std::move(json)));
            return result_to_json(std::move(result));
            
        } else
            FormatExcept("Pointer of ",module_name,"::",function," is null.");
    }
    catch (pybind11::error_already_set & e) {
        e.restore();
        
        if (PyErr_Occurred()) {
            PyErr_PrintEx(0);
            PyErr_Clear(); // this will reset the error indicator so you can run Python code again
        }
        
        _modules.at(module_name).release();
        //_modules.at(module_name) = pybind11::none();
        throw SoftException("Python runtime exception while running ", module_name.c_str(),"::", function.c_str(),"(): ", e.what());
        
    } catch(const std::exception& e) {
        throw SoftException("Non-python error while running ", module_name.c_str(),"::", function.c_str(),"(): ", e.what());
        
    } catch(...) {
        throw SoftException("Unknown exception while running ", module_name.c_str(),"::", function.c_str(),"().");
    }
    
    return std::nullopt;
}

std::string PythonIntegration::run_retrieve_str(const std::string& module_name, const std::string& function)
{
    check_correct_thread_id();
    
    std::unique_lock<std::mutex> guard(module_mutex);
    try {
        if(!CHECK_NONE(_modules.at(module_name))) {
            auto result = _modules.at(module_name).attr(function.c_str());
            guard.unlock();
            return result().cast<std::string>();
        }
    }
    catch (pybind11::error_already_set & e) {
        e.restore();

        _modules.at(module_name).release();
        throw SoftException("Python runtime exception while running ", module_name.c_str(),"::", function.c_str(),"(): ", e.what());
    }
    
    return "";
}

std::optional<std::string> PythonIntegration::variable_to_string(const std::string &name, const std::string &module_name) {
    // Ensure we are on the correct thread
    check_correct_thread_id();
    py::object var;

    if(module_name.empty()) {
        // Look in the global _locals dictionary
        if (not py::hasattr(*_locals, name.c_str())) {
            return std::nullopt;
        }
        var = _locals->attr(name.c_str());
    }
    else {
        // Look in the specified module
        if (_modules.count(module_name) == 0)
            return std::nullopt;
        auto &mod = _modules[module_name];
        if (CHECK_NONE(mod)
            || not py::hasattr(mod, name.c_str()))
        {
            return std::nullopt;
        }
        
        var = mod.attr(name.c_str());
    }

    // Check if the retrieved object is None or invalid
    if (CHECK_NONE(var))
        return std::nullopt;

    try {
        // Convert the object to its string representation.
        std::string repr = py::str(var).cast<std::string>();
        return repr;
    }
    catch(py::error_already_set &e) {
        e.restore();
        return std::nullopt;
    }
}

template<typename T>
T get_variable_internal(const std::string& name, const std::string& m) {
    PythonIntegration::check_correct_thread_id();
    
    try {
        if(m.empty()) {
            if(_locals->contains(name.c_str())) {
                if(!CHECK_NONE(_locals->attr(name.c_str())))
                    return _locals->attr(name.c_str()).cast<T>();
            }
        } else {
            if(_modules.count(m)) {
                auto &mod = _modules[m];
                if(!CHECK_NONE(mod))
                    if(!CHECK_NONE(mod.attr(name.c_str())))
                        return mod.attr(name.c_str()).cast<T>();
            }
        }
    } catch(py::error_already_set & e) {
        FormatExcept("Python runtime error: ", e.what());
    }
    
    throw SoftException("Cannot find variable ", name," in ", m,".");
}

template<> TREX_EXPORT std::string PythonIntegration::get_variable(const std::string& name, const std::string& m) {
    return get_variable_internal<std::string>(name, m);
}
template<> TREX_EXPORT float PythonIntegration::get_variable(const std::string& name, const std::string& m) {
    return get_variable_internal<float>(name, m);
}

template<typename T>
void set_function_internal(const char* name_, T&& f, const std::string& m) {
    PythonIntegration::check_correct_thread_id();
#ifdef TREX_PYTHON_DEBUG
    Print(fmt::clr<FormatColor::DARK_GRAY>("[py] "), "defining function ",m.c_str(),"::",name_);
#endif
    
    if(m.empty()) {
        _main.def(name_, std::move(f));
    } else {
        if(_modules.count(m)) {
            auto &mod = _modules[m];
            if(!CHECK_NONE(mod)) {
                mod.def(name_, std::move(f));
                return;
            }
        }
        
        throw SoftException("Cannot define function ",fmt::clr<FormatColor::DARK_CYAN>(m.c_str()),"::", fmt::clr<FormatColor::CYAN>(name_)," because the module ",fmt::clr<FormatColor::DARK_CYAN>(m.c_str())," does not exist (you should probably have a look at previous error messages).");
    }
}

bool PythonIntegration::valid(const std::string & name_, const std::string& m) {
    return /*exists(name_, m) &&*/ !is_none(name_, m);
}

bool PythonIntegration::exists(const std::string & name_, const std::string& m) {
    PythonIntegration::check_correct_thread_id();
    
    if(m.empty()) {
        return _main.contains(name_);
    } else {
        if(_modules.count(m)) {
            auto &mod = _modules[m];
            if(!CHECK_NONE(mod)) {
                return mod.contains(name_);
            }
        }
        
        throw SoftException("Cannot define function ",fmt::clr<FormatColor::DARK_CYAN>(m.c_str()),"::", fmt::clr<FormatColor::CYAN>(name_)," because the module ",fmt::clr<FormatColor::DARK_CYAN>(m.c_str())," does not exist (you should probably have a look at previous error messages).");
    }
}

std::vector<ModelConfig> PythonIntegration::set_models(const std::vector<ModelConfig>& config, const std::string& m) {
    PythonIntegration::check_correct_thread_id();
    
    try {
        if (m.empty()) {
            return py::cast<std::vector<ModelConfig>>(_main.attr("load_yolo")(config));
        }
        else {
            if (_modules.count(m)) {
                auto& mod = _modules[m];
                if (!CHECK_NONE(mod)) {
                    return py::cast<std::vector<ModelConfig>>(mod.attr("load_yolo")(config));
                }
            }
        
            throw SoftException("Cannot call function ", fmt::clr<FormatColor::DARK_CYAN>(m.c_str()), "::", fmt::clr<FormatColor::CYAN>("load_yolo"), " because the module ", fmt::clr<FormatColor::DARK_CYAN>(m.c_str()), " does not exist (you should probably have a look at previous error messages).");
        }
    } catch(py::error_already_set& e) {
        std::string what = e.what();
        //e.restore();
        throw SoftException("Cannot call function ", fmt::clr<FormatColor::DARK_CYAN>(m.c_str()), "::", fmt::clr<FormatColor::CYAN>("load_yolo"), " because ",what.c_str(),".");
    }
}

std::vector<track::detect::Result> PythonIntegration::predict(const std::shared_ptr<track::detect::YoloInput>& input, const std::string& m) {
    PythonIntegration::check_correct_thread_id();

    if (m.empty()) {
        return _main.attr("predict")(input).cast<std::vector<track::detect::Result>>();
    }
    else {
        if (_modules.count(m)) {
            auto& mod = _modules[m];
            if (!CHECK_NONE(mod)) {
                return mod.attr("predict")(input).cast<std::vector<track::detect::Result>>();
            }
        }

        throw SoftException("Cannot call function ", fmt::clr<FormatColor::DARK_CYAN>(m.c_str()), "::", fmt::clr<FormatColor::CYAN>("predict"), " because the module ", fmt::clr<FormatColor::DARK_CYAN>(m.c_str()), " does not exist (you should probably have a look at previous error messages).");
    }
}

std::vector<track::detect::Result> PythonIntegration::predict_frame(track::detect::Sam3Input&& input, const std::string& m) {
    PythonIntegration::check_correct_thread_id();

    if (m.empty()) {
        return _main.attr("predict_frame")(std::move(input)).cast<std::vector<track::detect::Result>>();
    }
    else {
        if (_modules.count(m)) {
            auto& mod = _modules[m];
            if (!CHECK_NONE(mod)) {
                return mod.attr("predict_frame")(std::move(input)).cast<std::vector<track::detect::Result>>();
            }
        }

        throw SoftException("Cannot call function ", fmt::clr<FormatColor::DARK_CYAN>(m.c_str()), "::", fmt::clr<FormatColor::CYAN>("predict_frame"), " because the module ", fmt::clr<FormatColor::DARK_CYAN>(m.c_str()), " does not exist (you should probably have a look at previous error messages).");
    }
}

// Forward declaration of the function to handle recursive calls
py::object json_to_pyobject(const glz::generic& j);

py::dict json_to_pydict(const glz::generic& j) {
    py::dict dict;
    if(j.is_null())
        return dict;
    
    for (const auto& [key, item] : j.get_object()) {
        dict[py::str(key)] = json_to_pyobject(item);
    }
    return dict;
}

py::list json_to_pylist(const glz::generic& j) {
    py::list list;
    for (const auto& item : j.get_array()) {
        list.append(json_to_pyobject(item));
    }
    return list;
}

py::object json_to_pyobject(const glz::generic& j) {
    if (j.is_null()) {
        return py::none();
    } else if (j.is_boolean()) {
        return py::bool_(j.get<bool>());
    } else if (j.is_number()) {
        // Checking for integer vs. floating-point
        //if (j.is_number_integer()) {
        //    return py::int_(j.get<int>());
        //} else {
            return py::float_(j.get<double>());
        //}
    } else if (j.is_string()) {
        return py::str(j.get<std::string>());
    } else if (j.is_array()) {
        return json_to_pylist(j);
    } else if (j.is_object()) {
        return json_to_pydict(j);
    }
    throw std::runtime_error("Unsupported JSON type");
}

void PythonIntegration::set_function(const char* name_, std::function<bool()> f, const std::string &m) {
    set_function_internal(name_, f, m);
}
void PythonIntegration::set_function(const char* name_, std::function<glz::generic()> f, const std::string &m) {
    set_function_internal(name_, [f = std::move(f)]() -> py::dict {
        //py::dict dict = json_to_pydict(f());
        try {
            glz::generic json = f();
            if(json.is_null()) {
                return py::none();
            }
            return json_to_pydict(std::move(json));
            
        } catch(py::error_already_set& e) {
            FormatExcept("Exception: ", e.what());
            e.restore();
        }
        return py::none();
    }, m);
}
void PythonIntegration::set_function(const char* name_, std::function<float()> f, const std::string &m) {
    set_function_internal(name_, f, m);
}
void PythonIntegration::set_function(const char* name_, std::function<void(float)> f, const std::string &m) {
    set_function_internal(name_, f, m);
}
void PythonIntegration::set_function(const char* name_, std::function<void(std::string)> f, const std::string &m) {
    set_function_internal(name_, f, m);
}
void PythonIntegration::set_function(const char* name_, std::function<void(std::vector<uint64_t> Ns,
                       std::vector<float> vector,
                       std::vector<float> masks,
                       std::vector<float> meta,
                       std::vector<int>, std::vector<int>)> f,
    const std::string &m)
{
    set_function_internal(name_, f, m);
}


void PythonIntegration::set_function(const char* name_, std::function<void(std::vector<float>)> f, const std::string &m)
{
    set_function_internal(name_, f, m);
}

void PythonIntegration::set_function(const char* name_, std::function<void(const std::vector<track::detect::Result>&)> f, const std::string& m)
{
    set_function_internal(name_, f, m);
}

void PythonIntegration::set_function(const char* name_, std::function<void(const std::vector<std::vector<cv::Mat>>&)> f, const std::string& m)
{
    auto fn = [f](py::list batch) {
        std::vector<std::vector<cv::Mat>> batch_vector;
        // Each item in the batch is a list of images
        for (py::handle img_list_handle : batch) {
            py::list img_list = py::cast<py::list>(img_list_handle);

            std::vector<cv::Mat> image_vector;
            for (py::handle np_img_handle : img_list) {
                py::array_t<uint8_t> np_img = py::cast<py::array_t<uint8_t>>(np_img_handle);
                py::buffer_info buf_info = np_img.request();

                int nrows = narrow_cast<int>(buf_info.shape[0]);
                int ncols = narrow_cast<int>(buf_info.shape[1]);
                int nchannels = buf_info.ndim == 3 ? narrow_cast<int>(buf_info.shape[2]) : 1;

                cv::Mat img(nrows, ncols, nchannels == 1 ? CV_8UC1 : CV_8UC3, buf_info.ptr);

                image_vector.push_back(img);
            }
            batch_vector.push_back(image_vector);
        }
        f(batch_vector);
    };

    set_function_internal(name_, fn, m);
}

void PythonIntegration::set_function(const char* name_, std::function<void(std::vector<uchar>&)> f, const std::string& m)
{
    auto fn = [f](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> input_array) {
        py::buffer_info buf_info = input_array.request();
        std::vector<uint8_t> vec(static_cast<uint8_t*>(buf_info.ptr),
            static_cast<uint8_t*>(buf_info.ptr) + buf_info.size);
        f(vec);
    };

    set_function_internal(name_, fn, m);
}

void PythonIntegration::set_function(const char* name_, std::function<void(std::vector<uint64_t>, std::vector<float>)> f, const std::string &m)
{
    set_function_internal(name_, f, m);
}

void PythonIntegration::set_function(const char* name_, std::function<void(std::vector<uchar>, std::vector<float>)> f, const std::string& m)
{
    set_function_internal(name_, f, m);
}

void PythonIntegration::set_function(const char* name_, std::function<void(std::vector<float>, std::vector<float>)> f, const std::string& m)
{
    set_function_internal(name_, f, m);
}

void PythonIntegration::set_function(const char* name_, std::function<void(std::vector<float>, std::vector<float>, std::vector<int>)> f, const std::string& m)
{
    set_function_internal(name_, f, m);
}

void PythonIntegration::set_function(const char* name_, std::function<void(std::vector<int>)> f, const std::string &m)
{
    set_function_internal(name_, f, m);
}

void PythonIntegration::set_function(const char* name_, cmn::package::F<void(std::vector<std::vector<float>>&&,std::vector<float>&&)>&& f, const std::string &m)
{
    set_function_internal(name_, [f = std::move(f)](std::vector<std::vector<float>>&& a,std::vector<float>&& b) mutable {
        f(std::move(a), std::move(b));
    }, m);
}

template<>
void PythonIntegration::set_function(const char* name_, cmn::package::F<void(std::vector<float>)>&& f, const std::string &m)
{
    set_function_internal(name_, [f = std::move(f)](std::vector<float> v) mutable {
        f(v);
    }, m);
}

template<>
void PythonIntegration::set_function(const char* name_, cmn::package::F<void(std::vector<int64_t>)>&& f, const std::string &m)
{
    set_function_internal(name_, [f = std::move(f)](std::vector<int64_t> v) mutable {
        f(v);
    }, m);
}

void PythonIntegration::set_function(const char* name_, std::function<void(std::vector<uchar>, std::vector<std::string>)> f, const std::string &m)
{
    set_function_internal(name_, f, m);
}

void PythonIntegration::unset_function(const char *name_, const std::string &m) {
    check_correct_thread_id();
#ifdef TREX_PYTHON_DEBUG
    Print(fmt::clr<FormatColor::DARK_GRAY>("[py] "), "Undefining function ",m.c_str(),"::",name_);
#endif
    if(m.empty()) {
        if(!CHECK_NONE(_main.attr(name_))) {
            _main.attr(name_) = nullptr;
        }
#ifdef TREX_PYTHON_DEBUG
        else
            FormatWarning("Cannot find ",std::string(name_)," in _main.");
#endif
    } else {
        if(_modules.count(m)) {
            auto &mod = _modules[m];
            if(!CHECK_NONE(mod)) {
                mod.attr(name_) = nullptr;
            }
        }
    }
}

bool PythonIntegration::is_none(const std::string& name, const std::string &m) {
    check_correct_thread_id();
    
    try {
        if(m.empty()) {
            if(py::hasattr(_main, name.c_str())
               && CHECK_NONE(_main.attr(name.c_str())))
            {
                return false;
            }
            
        } else {
            if(_modules.count(m)) {
                auto &mod = _modules[m];
                if(!CHECK_NONE(mod)
                   && py::hasattr(mod, name.c_str()))
                {
                    if(!CHECK_NONE(mod.attr(name.c_str())))
                        return false;
                }
            }
        }
    } catch(py::error_already_set& e) {
        e.restore();
    }
    
    return true;
}

void PythonIntegration::convert_python_exceptions(std::function<void()>&& fn)
{
    try {
        fn();
    } catch(py::error_already_set& e) {
        e.restore();
        throw SoftException(e.what());
    }
}

/*/else SOFT_EXCEPTION("Cannot find key '%S'.", &m); \*/
#define IMPL_VARIABLE_SHAPE(T) void PythonIntegration::set_variable(const std::string& name, const std::vector< T >& input, const std::string& m, const std::vector<size_t>& shapes, const std::vector<size_t>& strides) {\
    check_correct_thread_id(); \
    if(m.empty()) \
        (*_locals)[name.c_str()] = pybind11::array_t<T> ( !shapes.empty() ? shapes : std::vector<size_t>{ input.size() }, !strides.empty() ? strides : std::vector<size_t>{ sizeof(T) }, input.data() ); \
    else if(_modules.count(m)) { \
        auto &mod = _modules[m]; \
        if(mod.ptr() != nullptr) \
            mod.attr(name.c_str()) = pybind11::array_t<T> ( !shapes.empty() ? shapes : std::vector<size_t>{ input.size() }, !strides.empty() ? strides : std::vector<size_t>{ sizeof(T) }, input.data() ); \
    } \
}
#define IMPL_VARIABLE(T) void PythonIntegration::set_variable(const std::string& name, T input, const std::string& m) {\
    check_correct_thread_id(); \
    if(m.empty()) \
        (*_locals)[name.c_str()] = input; \
    else if(_modules.count(m)) { \
        auto &mod = _modules[m]; \
        if(mod.ptr() != nullptr) \
            mod.attr(name.c_str()) = input; \
    } \
}
IMPL_VARIABLE(const std::vector<Image::SPtr>&)
IMPL_VARIABLE(const std::vector<Image::Ptr>&)
IMPL_VARIABLE_SHAPE(long_t)
IMPL_VARIABLE_SHAPE(uint32_t)
IMPL_VARIABLE_SHAPE(float)
IMPL_VARIABLE(float)
IMPL_VARIABLE(long_t)
IMPL_VARIABLE(const std::string&)
IMPL_VARIABLE(const char*)
IMPL_VARIABLE(bool)
IMPL_VARIABLE(uint64_t)

void PythonIntegration::set_variable(const std::string & name, Size2 v, const std::string& m) {
    check_correct_thread_id();
    
    std::vector<Float2_t> vec{
        v.width, v.height
    };
    if(m.empty())
        (*_locals)[name.c_str()] = vec;
    else if(_modules.count(m)) {
        auto &mod = _modules[m];
        if(mod.ptr() != nullptr)
            mod.attr(name.c_str()) = vec;
    }
}

void PythonIntegration::set_variable(const std::string & name, Vec2 v, const std::string& m) {
    check_correct_thread_id();
    
    std::vector<Float2_t> vec{
        v.x, v.y
    };
    if(m.empty())
        (*_locals)[name.c_str()] = vec;
    else if(_modules.count(m)) {
        auto &mod = _modules[m];
        if(mod.ptr() != nullptr)
            mod.attr(name.c_str()) = vec;
    }
}

void PythonIntegration::set_variable(const std::string & name, const std::vector<Idx_t> & v, const std::string& m) {
    check_correct_thread_id();
    
    std::vector<uint32_t> copy(v.size());
    for(size_t i=0; i<v.size(); ++i) {
        copy[i] = v[i].get();
    }
    
    if(m.empty())
        (*_locals)[name.c_str()] = copy;
    else if(_modules.count(m)) {
        auto &mod = _modules[m];
        if(mod.ptr() != nullptr)
            mod.attr(name.c_str()) = copy;
    }
}

void PythonIntegration::set_variable(const std::string & name, const std::vector<Vec2> & v, const std::string& m) {
    check_correct_thread_id();
    
    std::vector<float> copy(v.size() * 2);
    for(size_t i=0; i<v.size(); ++i) {
        copy[i * 2u] = v[i].x;
        copy[i * 2u + 1u] = v[i].y;
    }
    py::array_t<float> a(std::vector<size_t>{v.size(), 2}, copy.data());
    
    
    if(m.empty())
        (*_locals)[name.c_str()] = copy;
    else if(_modules.count(m)) {
        auto &mod = _modules[m];
        if(mod.ptr() != nullptr)
            mod.attr(name.c_str()) = copy;
    }
}

void PythonIntegration::set_variable(const std::string & name, const std::vector<std::string> & v, const std::string& m) {
    check_correct_thread_id();
    
    if(m.empty())
        (*_locals)[name.c_str()] = v;
    else if(_modules.count(m)) {
        auto &mod = _modules[m];
        if(mod.ptr() != nullptr)
            mod.attr(name.c_str()) = v;
    }
}

bool PythonIntegration::is_correct_thread_id() {
    std::shared_lock guard(initialize_mutex);
    return std::this_thread::get_id() == _saved_id;
}

void PythonIntegration::check_correct_thread_id() {
    if(is_correct_thread_id())
        return;
    
    throw U_EXCEPTION("Executing python code in wrong thread (",get_thread_name(),").");
}

void PythonIntegration::execute(const std::string& cmd, bool safety_check)  {
    if(safety_check)
        check_correct_thread_id();
    
    try {
        pybind11::exec(cmd, pybind11::globals(), *_locals);
    }
    catch (pybind11::error_already_set & e) {
        if (e.what()) {
            throw SoftException(e.what());
        }
        else {
            throw SoftException("Unknown error message from Python.");
        }
    }
}
void PythonIntegration::import_module(const std::string& name) {
    check_module(name);
}

void PythonIntegration::unload_module(const std::string& name) {
    check_correct_thread_id();
    
    std::lock_guard<std::mutex> guard(module_mutex);
    if(_module_contents.contains(name))
        _module_contents.erase(name);

    try {
        _modules.erase(name);
        py::module_::import("sys").attr("modules").attr("pop")(name, py::none());
    }
    catch (pybind11::error_already_set & e) {
        throw SoftException(e.what());
    }
}

}

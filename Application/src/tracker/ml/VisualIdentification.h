#pragma once

#include <commons.pc.h>
#include <core/Network.h>
#include <misc/Image.h>
#include <misc/PackLambda.h>
#include <core/idx_t.h>
#include <misc/ranges.h>
#include <tracking/TrainingData.h>
#include <core/SoftException.h>
#include <core/DetectionTypes.h>

namespace cmn {
namespace file {
class Path;
}
}

namespace track {
struct BasicStuff;
struct PostureStuff;
}

ENUM_CLASS(Python::, TrainingMode,
    None,
    Restart,
    Apply,
    Continue,
    Accumulate,
    LoadWeights
)

namespace Python {
template<typename T>
concept image_ptr =    cmn::_clean_same<T, cmn::Image::SPtr>
                    || cmn::_clean_same<T, cmn::Image::Ptr>;

class VINetwork {
protected:
    Network _network;
    using callback_t = cmn::package::F<void(std::vector<std::vector<float>>&&,std::vector<float>&&)>;
    std::shared_ptr<track::TrainingData> _last_training_data;
    
public:
    struct Settings {
        cmn::Size2 image_size;
        default_config::individual_image_normalization_t::Class normalization;
        std::optional<double> image_scale;
        default_config::visual_identification_version_t::Class model_version;

        bool midline_invert{false};
        int track_threshold{0};

        glz::generic to_json() const;
        bool operator==(const Settings&) const = default;
    };

    struct Status {
        bool busy{false};
        std::shared_ptr<const track::vi::VIWeights> weights;
        // Changes even when a newly loaded model has identical checkpoint metadata.
        uint64_t revision{0};
        
        bool has_weights() const { return weights && weights->valid(); }
        auto operator<=>(const Status& other) const = default;
    };
    
protected:
    std::mutex _data_mutex;
    Status _status;
    cmn::CallbackFuture _settings_callback;
    std::map<const char*, std::function<void(float percent, const std::string&)>> _callbacks;
    std::function<bool()> abort_function, skip_function;
    
private:
    VINetwork();
    
public:
    //! VINetwork can only be instantiated once. The life-time is managed
    //! internally.
    static std::shared_ptr<VINetwork> instance();
    
    //! Returns the current status.
    static Status status();
    void invalidate_predictions();
    static Settings settings();
    
    static void set_abort_training(std::function<bool()>);
    static void set_skip_button(std::function<bool()>);
    
    //! The recording's VI output path under output_dir/output_prefix/vi.
    static cmn::file::Path network_path(std::string_view suffix = "_weights", const cmn::Configuration* = nullptr);
    static cmn::file::Path prepare_output_path();
    static cmn::file::Path default_weights_path(const cmn::Configuration* = nullptr);
    
    //! Generated based on classes()
    static size_t number_classes();
    
    //! Generated based on track_max_individuals, a set of all ID numbers
    static std::set<track::Idx_t> classes();
    
    //! TODO: MISSING <placeholder>
    static float percent();
    
    static void add_percent_callback(const char* identifier, std::function<void(float percent, const std::string&)>&&);
    
    bool train(std::shared_ptr<track::TrainingData> data,
               const cmn::FrameRange& global_range,
               TrainingMode::Class load_results,
               uchar gpu_max_epochs,
               bool dont_save,
               float *worst_accuracy_per_class,
               int accumulation_step);
    
    //! Initializes network, and loads weights if available
    //! (according to network_path)
    void load_weights(cmn::file::Path path = {});
    
    //! Checks for saved weights in the default VI location or the previous output location.
    static bool weights_available();
    
    struct WeightReview {
        track::vi::VIWeights weights;
        // Recording values for settings that differ from the checkpoint.
        std::map<std::string, std::string> changes;

        std::string saved_value(const std::string& key) const;
        void load(const std::set<std::string>& selected) const;
    };
    enum class WeightLookup { Compatible, Review, ReviewFromDisk };
    static std::expected<WeightReview, std::string> get_available_weights(WeightLookup = WeightLookup::Compatible);

    //! Based on Basic/Posture information, determines whether an image
    //! is eligable for apply/recognition
    static bool is_good(const track::BasicStuff*, const track::PostureStuff*);
    
    //! A copy needs to be made :-(
    template<typename T>
        requires image_ptr<T>
    auto probabilities(const std::vector<T>& images) {
        return probabilities(std::vector<T>(images));
    }
    
    //! Return a list of probabilities per image passed.
    //! The list of probabilities is NxM, where M is the #fish
    //! and N #images.
    template<typename T>
        requires image_ptr<T>
    std::vector<float> probabilities(std::vector<T>&& images) {
        std::promise<std::vector<float>> prom;
        auto future = prom.get_future();
        
        probabilities(std::move(images), [N = images.size(), prom = std::move(prom)](auto &&values, auto &&indexes) mutable
        {
            try {
                prom.set_value(transform_results(N, std::move(indexes), std::move(values)));
            } catch(...) {
                prom.set_exception(std::current_exception());
                //throw;
            }
        }).get();
        
        if(not future.valid()) {
            throw cmn::SoftException("Invalid future.");
        }
        return future.get();
    }
    
    //! Holds a number of samples + probability values
    //! from a prediction.
    struct Average {
        float samples; // samples / value in values
        std::vector<float> values; // length = N identities
        
        std::string toStr() const;
    };
    
    template<typename T>
        requires image_ptr<T>
    std::map<track::Idx_t, Average> paverages(
              const std::vector<track::Idx_t>& ids,
              std::vector<T>&& images)
    {
        auto probs = probabilities(std::move(images));
        
        using namespace track;
        
        const auto N = number_classes();
        const auto identities = classes();
        
        std::map<Idx_t, Average> averages;
        
        for(size_t i=0; i<ids.size(); ++i) {
            auto start = probs.begin() + (i    ) * N;
            auto end   = probs.begin() + (i + 1) * N;
            
            auto& [samples, values] = averages[ids[i]];
            assert(*start >= 0);
            
            if(values.empty()) {
                values.resize(N);
                samples = 0;
            }
            
            ++samples;
            
            assert(values.size() == N);
            std::transform(start, end, values.begin(), values.begin(), std::plus<>{});
        }
        
        for(auto &[k, v] : averages)
            std::transform(v.values.begin(), v.values.end(), v.values.begin(), [N = float(v.samples)](auto v){ return v / N; });
        
        return averages;
    }
    
    //! Schedules a probabilities retrieval/prediction with a callback.
    //! Assumes that weights are valid and a network has been loaded.
    //! Can be async / sync depending on whether it was called in the correct thread.
    //! @param images the images to be identified
    //! @param callback is a callable that takes void(vector<vector<float>>&&, vector<float>&&)
    //! @throws SoftException if no weights have been loaded yet / trained
    [[nodiscard]] std::future<void> probabilities(std::vector<cmn::Image::Ptr>&& images, callback_t&& callback);
    [[nodiscard]] std::future<void> probabilities(std::vector<cmn::Image::SPtr>&& images, callback_t&& callback);

    template<typename TCallback>
    [[nodiscard]] std::future<void> probabilities(std::vector<cmn::Image::Ptr>&& images, TCallback&& callback) {
        callback_t wrapped([callback = std::forward<TCallback>(callback)](
            std::vector<std::vector<float>>&& values,
            std::vector<float>&& indexes) mutable
        {
            callback(std::move(values), std::move(indexes));
        });
        return probabilities(std::move(images), std::move(wrapped));
    }

    template<typename TCallback>
    [[nodiscard]] std::future<void> probabilities(std::vector<cmn::Image::SPtr>&& images, TCallback&& callback) {
        callback_t wrapped([callback = std::forward<TCallback>(callback)](
            std::vector<std::vector<float>>&& values,
            std::vector<float>&& indexes) mutable
        {
            callback(std::move(values), std::move(indexes));
        });
        return probabilities(std::move(images), std::move(wrapped));
    }
    
    static std::future<void> clear_caches();
    static std::future<void> unload_weights();
    static std::shared_ptr<const cmn::Size2> hold_image_size();
    static void weights_moved(const std::map<std::string, std::string>& paths);
    
private:
    static void set_variables_internal(auto&&, callback_t&&);
    static void set_variables(std::vector<cmn::Image::Ptr>&&, callback_t&&);
    static void set_variables(std::vector<cmn::Image::SPtr>&&, callback_t&&);
    void setup(bool force);
    static void settings_changed();
    void refresh_settings();
    
    void set_work_variables(bool force);
public:
    static void unset_work_variables();
    static void set_status(Status);
    
private:
    void reinitialize_internal();
    void load_weights_internal(const cmn::file::Path&);
    
public:
    static std::vector<float> transform_results(
         const size_t N,
         std::vector<float>&& indexes,
         std::vector<std::vector<float>>&& values);
    
    ~VINetwork();
};

}

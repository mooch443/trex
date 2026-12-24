#include <commons.pc.h>
#include "gtest/gtest.h"
#include <misc/parse_parameter_lists.h>
#include <misc/Timer.h>
#include <misc/Path.h>
#include <misc/default_settings.h>
#include <gui/types/StaticText.h>
#include <data/IndividualCache.h>
#include <misc/detail.h>
#include <ui/RecentItems.h>
#include <gui/dyn/ParseText.h>
#include <gui/dyn/VarProps.h>
#include <gui/dyn/Context.h>
#include <gui/dyn/State.h>
#include <gui/dyn/CTimer.h>
#include <gui/dyn/Action.h>
#include <gui/dyn/ResolveVariable.h>
#include <gui/DynamicGUI.h>
#include <core/idx_t.h>
#include <core/VideoInfo.h>
#include <core/DetectionTypes.h>
#include <core/FrameTags.h>
#include <core/GPURecognitionTypes.h>
#include <file/PathArray.h>
#include <misc/zipper.h>
#include <core/FOI.h>
#include <core/TrackingSettings.h>
#include <gui/dyn/UnresolvedStringPattern.h>
#include <misc/Median.h>
#include <misc/CommandLine.h>

static_assert(cmn::Meta::name<glz::generic>() == "json");

static constexpr auto lower = cmn::utils::lowercase("hiIbImS");

using namespace cmn;
using namespace utils;

/**
 
 { "type":"vlayout", "pos":[20,10], "pad":[5,5,5,5],
   "children": [
   { "type": "hlayout", "pad":[0,0,10,5], "children": [
       { "type": "button", "text": "Quit", "action": "QUIT"},
       { "type": "collection", "children": [
         {"type": "text", "text": "Hello World!"}
       ]}
   ]},
   { "type": "textfield",
     "size":[500,40],
     "color":[255,0,255,255],
     "action":"QUIT"
   },
   {"type":"stext",
   "text":"{mouse.x} {window_size.w} {video_length} -- {*:{video_length}:{/:{mouse.x}:{window_size.w}}}"
 }
 
 
 */


namespace track::detect {
std::ostream& operator<<(std::ostream& os, const KeypointNames& dt)
{
    os << dt.toStr();
    return os;
}

}

namespace dyn {
enum class Align {
    left, center, right, verticalcenter
};

struct Font {
    std::optional<Float2_t> size;
    std::optional<dyn::Align> align;
};

using Color = std::vector<uint8_t>;
using Loc = std::array<Float2_t, 2>;

struct Template {
    std::string text;
    std::optional<std::string> detail;
    std::optional<std::string> action;
};

struct Object {
    std::string type;
    std::optional<dyn::Loc> pos, max_size, size;
    std::optional<std::array<Float2_t, 4>> pad;
    std::optional<dyn::Color> color, line, fill, horizontal_clr, vertical_clr;
    std::optional<std::vector<Object>> children;
    std::optional<std::string> text, action, var;
    std::optional<bool> clickable, foldable, folded;
    std::optional<Template> schablone;
    std::optional<dyn::Font> font;
    std::optional<std::vector<std::string>> modules;
    std::shared_ptr<Object> then;
    std::shared_ptr<Object> _else;
    std::shared_ptr<Object> preview;
};

struct MainFile {
    std::vector<Object> objects;
    std::optional<glz::generic> defaults;
};


}

template <>
struct glz::meta<dyn::Object> {
   using T = dyn::Object;
   static constexpr auto value = object(&T::type,  //
                                        &T::pos, &T::max_size, &T::size,
                                        &T::pad,
                                        &T::color, &T::line, &T::fill, &T::horizontal_clr, &T::vertical_clr,
                                        &T::children,
                                        &T::text, &T::action, &T::var,
                                        &T::clickable, &T::foldable, &T::folded,
                                        &T::schablone,
                                        &T::font,
                                        &T::modules,
                                        &T::then,
                                        "else", &T::_else,
                                        &T::preview);
};

template <>
struct glz::meta<dyn::Align> {
   using enum dyn::Align;
   static constexpr auto value = enumerate(left,
                                           center,
                                           right,
                                           verticalcenter
   );
};

struct StructTest {
    uint64_t number;
    std::string text;
    std::optional<std::map<std::string, double>> numbers;
};

static const auto recent_items_test = R"({"entries":[{"created":"1722898354365058","filename":"/Users/user/Downloads/MatrixIssues/20240407_130252","modified":"1722898656173724","name":"/Users/user/Downloads/MatrixIssues/20240407_130252","output_dir":"","output_prefix":"","settings":{"cam_matrix":[0.9162667552083333,0,0.5045229020833334,0,1.6345315185185185,0.5236356972222223,0,0,1],"cam_undistort":true,"cam_undistort_vector":[-0.314080328,-0.0967427775,-0.000260259724,0.000191272304,0.476336027],"cm_per_pixel":0.019999999552965164,"detect_skeleton":["human",[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]]],"detect_threshold_is_absolute":false,"function_test":null,"individual_image_scale":0.6000000238418579,"midline_stiff_percentage":0.10000000149011612,"output_dir":"","source":"/Users/user/Downloads/MatrixIssues/20240407_130252.MOV","threshold":40,"track_threshold_is_absolute":false,"track_include":[[[1501,817],[463,841],[461,351],[1489,337]],[[1498,803],[1497,847],[456,861],[459,828]],[[1517,300],[1492,347],[456,364],[444,305]],[[498,853],[432,857],[430,316],[490,337]],[[1540,841],[1492,834],[1479,317],[1510,323]]],"track_max_individuals":2,"track_max_speed":40,"track_posture_threshold":9,"track_size_filter":[[0.25,1.5]],"track_threshold":40}},{"created":"1720779303324089","filename":"","modified":"1720779303324089","name":"/Users/user/Videos/tmp/juvenile_birchmanni_4_Trial12_UN_UN","output_dir":"","output_prefix":"","settings":{"blob_split_algorithm":"fill","calculate_posture":false,"cwd":"/Users/user/trex/Application/beta/Debug","detect_model":"yolov8x-pose","individual_image_normalization":"moments","meta_encoding":"r3g3b2","meta_source_path":"/Users/user/Downloads/juvenile_birchmanni_4_Trial12_UN_UN.mov","source":"/Users/user/Downloads/juvenile_birchmanni_4_Trial12_UN_UN.mov","track_do_history_split":false,"track_max_reassign_time":1}},{"created":"1720779303320210","filename":"","modified":"1720779303320210","name":"/Users/user/Videos/tmp/002_full_pilot","output_dir":"","output_prefix":"","settings":{"cm_per_pixel":0.019999999552965164,"detect_skeleton":["human",[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]]],"gpu_torch_no_fixes":true,"output_dir":"/Users/user/Videos/tmp","recognition_segment_add_factor":1,"source":"/Users/user/Downloads/002_full_pilot.MP4","track_max_individuals":4,"track_threshold":15}},{"created":"1720779303312230","filename":"","modified":"1720779303312230","name":"/Users/user/Downloads/002_full_pilot","output_dir":"","output_prefix":"","settings":{"cm_per_pixel":0.10000000149011612,"detect_skeleton":["human",[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]]],"gpu_torch_no_fixes":true,"gui_focus_group":[2],"gui_show_individual_preview":true,"heatmap_ids":[2],"individual_image_size":[80,80],"manual_matches":{"0":{"0":331361215,"1":362298148,"2":365449625,"3":50918454}},"manual_splits":{"10145":[1798340233],"10147":[1794669897],"10392":[1616404981],"10755":[432130367],"11032":[429400456],"11477":[1531453472],"11488":[1524637286],"11966":[152144770],"11968":[148474138],"12968":[183080834],"12993":[230779254],"12996":[228680390],"13308":[227114888],"14421":[174613835],"14426":[171468834],"14944":[1822521131],"15312":[1574971339],"15318":[1578641100],"16071":[66138639],"1653":[67681770],"16850":[913424684],"17002":[44104078],"1732":[67152321],"17605":[1929459522],"17896":[216569868],"17897":[207132831],"17944":[222846982],"17946":[228613767],"18586":[1881244567],"20015":[175739857],"20510":[465689085],"20807":[340865054],"20811":[343485149],"2238":[469772213],"23193":[53004033],"23197":[52479054],"24079":[97563986],"25172":[1928388496],"25174":[1925242007],"27190":[75032149],"27266":[72926034],"278":[1093151078],"280":[1094199649],"2891":[1940964054],"29018":[1131421509],"30853":[1362219416],"31401":[743976203],"31406":[745024848],"31460":[743452091],"3195":[1486995894],"34363":[229209693],"3446":[307347713],"3626":[77129362],"37473":[1757510170],"38899":[1612717393],"3899":[578302611],"44644":[1779992133],"44680":[1758495877],"45275":[109088291],"4540":[1935218378],"4601":[1924228299],"4603":[1903257168],"4821":[1159321968],"4825":[1155127728],"50231":[267946708],"50759":[1803052086],"50932":[1842905049],"54123":[37802975],"5500":[436217029],"5506":[433071617],"55981":[688400379],"57154":[1944147094],"57158":[1937328989],"6038":[922830723],"6039":[923879310],"61508":[217617076],"62288":[1944102445],"62304":[1904777172],"62306":[1900582039],"62552":[1461727497],"62557":[1458582283],"6325":[1518979461],"63657":[1690912047],"67618":[84490233],"6805":[1075946738],"68194":[313629355],"68199":[285841900],"68400":[75552263],"7599":[1828216105],"7649":[1832936187],"7681":[1843423414],"7726":[1867022998],"8488":[370266431],"8495":[351391185],"8496":[402771064],"8499":[382847024],"8555":[144804749],"9027":[1344294991],"9280":[1530968058],"9464":[40954656],"9470":[40955829]},"output_dir":"","segment_size_filter":[[0.10000000149011612,100]],"source":"/Users/user/Downloads/002_full_pilot.MP4","threshold":15,"track_ignore":[[[679,2097],[6,2147],[3,1663]],[[499,10],[6,351],[2,3]],[[3834,2152],[3284,2130],[3832,1723]]],"track_max_individuals":4,"track_max_speed":100,"track_size_filter":[[1.5,10]],"track_threshold":15}}],"modified":"1723213416841714"})";

namespace cmn::gui::dyn {

using namespace cmn::utils;

constexpr auto merge_time_threshold = ParameterHistory::merge_time_threshold + 1ms;

TEST(GlobalSettingsTests, HistoryDisabledByDefault) {
    ParameterHistory history;
    sprite::Map values;
    values["test"] = int(1);
    history.value_changed(AccessLevelType::PUBLIC, values, "test");

    history.before_value_changed(AccessLevelType::PUBLIC, values, "test");
    values["test"] = int(2);
    history.value_changed(AccessLevelType::PUBLIC, values, "test");

    EXPECT_TRUE(history.empty());
    EXPECT_FALSE(history.last_changed("test").has_value());
    EXPECT_FALSE(history.last_value_of("test").has_value());
    EXPECT_FALSE(history.undo(values).has_value());
    EXPECT_FALSE(history.redo(values).has_value());
    EXPECT_EQ(values.at("test").value<int>(), 2);
}

TEST(GlobalSettingsTests, HistoryMonitoringCanBeDisabled) {
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
        config.values["test"] = int(1);
        ASSERT_TRUE(config.history.last_value_of("test").has_value());

        config.history.set_monitor_level(std::nullopt);
        config.values["test"] = int(2);
        ASSERT_TRUE(config.history.last_value_of("test").has_value());
        EXPECT_EQ(config.history.last_value_of("test")->value<int>(), 1);
        EXPECT_TRUE(config.history.empty());

        config.history.reset(AccessLevelType::PUBLIC);
        config.values["test"] = int(3);
        ASSERT_TRUE(config.history.last_value_of("test").has_value());
        EXPECT_EQ(config.history.last_value_of("test")->value<int>(), 3);

        config.history.reset();
        config.values["test"] = int(4);
        EXPECT_TRUE(config.history.empty());
        EXPECT_FALSE(config.history.last_value_of("test").has_value());
        EXPECT_FALSE(config.undo().has_value());
        EXPECT_FALSE(config.redo().has_value());
        EXPECT_EQ(config.values.at("test").value<int>(), 4);
    });
}

TEST(SpriteMapTests, CopyAssignmentDefersChangeCallbacks) {
    sprite::Map values;
    values["a"] = int(1);
    values["b"] = int(2);
    values["removed"] = true;
    sprite::Map source;
    source["a"] = int(3);
    source["b"] = int(4);
    source["added"] = int(5);
    source["silent"] = int(6);

    bool copying = false;
    std::map<std::string, int> changes;
    values.register_general_callback([&](std::string_view name) {
        if(copying) {
            EXPECT_EQ(values.at("a").value<int>(), 3);
            EXPECT_EQ(values.at("b").value<int>(), 4);
            ++changes[std::string(name)];
        }
    });
    values["a"].get().registerBeforeWriteCallback([&](auto) {
        EXPECT_EQ(values.at("a").value<int>(), 1);
        values["b"] = int(9);
    });
    int pending_changes = 0, silent_changes = 0;
    auto pending = values.register_callbacks({"added"}, [&](auto) {
        EXPECT_EQ(values.at("b").value<int>(), 4);
        ++pending_changes;
    });
    auto silent = values.register_callbacks<sprite::RegisterInit::DONT_TRIGGER>(
        {"silent"}, [&](auto) { ++silent_changes; });

    copying = true;
    values = source;
    EXPECT_EQ(values.size(), source.size());
    for(const auto& name : source.keys())
        EXPECT_EQ(values.at(name).value<int>(), source.at(name).value<int>());
    EXPECT_EQ(changes, (std::map<std::string, int>{{"a", 1}, {"b", 1}, {"added", 1}, {"silent", 1}}));
    EXPECT_EQ(pending_changes, 1);
    EXPECT_EQ(silent_changes, 0);
    values.unregister_callbacks(std::move(pending));
    values.unregister_callbacks(std::move(silent));
}

TEST(SpriteMapTests, CopyAssignmentRestoresCallbacksAfterFailure) {
    sprite::Map values;
    values["a"] = int(1);
    values["b"] = int(2);
    sprite::Map source;
    source["a"] = int(3);
    source["b"] = int(4);
    int changes = 0;
    values.register_general_callback([&](auto) { ++changes; });
    auto before = values["a"].get().registerBeforeWriteCallback([](auto) {
        throw std::runtime_error("write failed");
    });

    EXPECT_THROW(values = source, std::runtime_error);
    values["a"].get().unregisterBeforeWriteCallback(before);
    changes = 0;
    values["a"] = int(5);
    values["b"] = int(6);
    values["added"] = int(7);
    EXPECT_EQ(changes, 3);
}

TEST(SpriteMapTests, CopyAssignmentPreservesCallbacksAcrossTypeChanges) {
    sprite::Map values;
    values["value"] = int(1);
    sprite::Map source;
    source["value"] = std::string("changed");
    int before_changes = 0, changes = 0;
    values["value"].get().registerBeforeWriteCallback([&](auto) { ++before_changes; });
    auto callback = values.register_callbacks<sprite::RegisterInit::DONT_TRIGGER>(
        {"value"}, [&](auto) { ++changes; });

    values = source;
    EXPECT_EQ(values.at("value").value<std::string>(), "changed");
    EXPECT_EQ(changes, 1);
    values["value"] = std::string("after copy");
    EXPECT_EQ(before_changes, 1);
    EXPECT_EQ(changes, 2);
    values.unregister_callbacks(std::move(callback));
    values["value"] = std::string("unregistered");
    EXPECT_EQ(changes, 2);
}

TEST(GlobalSettingsTests, DiscardingMutableSnapshotPreservesLaterLiveEdits) {
    const auto restore = GlobalSettings::read(GlobalSettings::snapshot);
    SETTING(output_prefix) = file::RelativePath("original");
    auto snapshot = GlobalSettings::mutable_snapshot();
    EXPECT_EQ(snapshot->config.at("output_prefix").value<file::RelativePath>().str(), "original");

    snapshot->config.values["output_prefix"] = file::RelativePath("preview");
    EXPECT_EQ(READ_SETTING(output_prefix, file::RelativePath).str(), "original");

    SETTING(output_prefix) = file::RelativePath("edited");
    EXPECT_EQ(snapshot->config.at("output_prefix").value<file::RelativePath>().str(), "preview");
    snapshot.reset();
    EXPECT_EQ(READ_SETTING(output_prefix, file::RelativePath).str(), "edited");
}

TEST(GlobalSettingsTests, ApplyingMutableSnapshotNotifiesExistingCallbacks) {
    const auto restore = GlobalSettings::read(GlobalSettings::snapshot);
    SETTING(output_prefix) = file::RelativePath("original");
    std::string observed_prefix;
    auto callback = GlobalSettings::register_callbacks<sprite::RegisterInit::DONT_TRIGGER>(
        {"output_prefix"}, [&](auto) { observed_prefix = READ_SETTING(output_prefix, file::RelativePath).str(); });

    auto snapshot = GlobalSettings::mutable_snapshot();
    snapshot->config.values["output_prefix"] = file::RelativePath("converted");
    EXPECT_TRUE(observed_prefix.empty());

    snapshot->apply();
    EXPECT_EQ(observed_prefix, "converted");
    SETTING(output_prefix) = file::RelativePath("tracked");
    EXPECT_EQ(observed_prefix, "tracked");
    GlobalSettings::unregister_callbacks(std::move(callback));
}

TEST(GlobalSettingsTests, FilteredSnapshotNotifiesAfterAllImportedValuesAreAvailable) {
    const auto restore = GlobalSettings::read(GlobalSettings::snapshot);
    SETTING(track_threshold) = int(15);
    SETTING(individual_prefix) = std::string("fish");
    SETTING(output_prefix) = file::RelativePath("current");

    auto imported = GlobalSettings::mutable_snapshot();
    imported->config.values["track_threshold"] = int(27);
    imported->config.values["individual_prefix"] = std::string("guppy");
    imported->config.values["output_prefix"] = file::RelativePath("other-recording");

    std::vector<std::string> changes;
    auto callback = GlobalSettings::register_callbacks<sprite::RegisterInit::DONT_TRIGGER>(
        {"track_threshold", "individual_prefix", "output_prefix"}, [&](auto key) {
            changes.emplace_back(key);
            EXPECT_EQ(READ_SETTING(track_threshold, int), 27);
            EXPECT_EQ(READ_SETTING(individual_prefix, std::string), "guppy");
            EXPECT_EQ(READ_SETTING(output_prefix, file::RelativePath).str(), "current");
        });

    imported->apply({"output_prefix"});
    GlobalSettings::unregister_callbacks(std::move(callback));
    std::sort(changes.begin(), changes.end());
    EXPECT_EQ(changes, (std::vector<std::string>{"individual_prefix", "track_threshold"}));
}

TEST(GlobalSettingsTests, SnapshotRestoresConfigurationAndDefaults) {
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.values["source"] = file::PathArray::from_input("input/recording.pv");
        config.values["output_dir"] = file::Path("input");
        config.values["output_prefix"] = file::RelativePath("session");
        config.values["filename"] = file::Filename("recording");
        config.defaults["output_prefix"] = file::RelativePath("default");
        config.examples["output_prefix"] = file::RelativePath("example");
        config.docs["output_prefix"] = "prefix documentation";
        config.access["output_prefix"] = AccessLevelType::PUBLIC;
        config.history.push().values["output_prefix"] = file::RelativePath("session");
    });
    GlobalSettings::set_current_defaults(sprite::Map{"output_prefix", file::RelativePath("current")});
    GlobalSettings::set_current_defaults_with_config(sprite::Map{"output_prefix", file::RelativePath("configured")});
    auto before = GlobalSettings::read([](const Configuration& config) {
        return GlobalSettings::snapshot(config);
    });

    int changes = 0;
    auto callback = GlobalSettings::register_callbacks({"output_prefix"}, [&](auto) { ++changes; });
    GlobalSettings::write([](Configuration& config) {
        config.values["source"] = file::PathArray::from_input("original/recording.mp4");
        config.values["output_dir"] = file::Path("original");
        config.values["output_prefix"] = file::RelativePath("changed");
        config.values["filename"] = file::Filename("changed");
        config.values["snapshot_added_setting"] = true;
        config.defaults["output_prefix"] = file::RelativePath("changed");
        config.examples.erase("output_prefix");
        config.docs.clear();
        config.access.clear();
        config.history.clear();
    });
    GlobalSettings::set_current_defaults(sprite::Map{"output_prefix", file::RelativePath("changed")});
    GlobalSettings::set_current_defaults_with_config(sprite::Map{"output_prefix", file::RelativePath("changed")});
    GlobalSettings::write([&](Configuration& config) { before->rollback(config); });

    GlobalSettings::read([](const Configuration& config) {
        EXPECT_EQ(config.values.at("source").value<file::PathArray>(), file::PathArray::from_input("input/recording.pv"));
        EXPECT_EQ(config.values.at("output_dir").value<file::Path>(), file::Path("input"));
        EXPECT_EQ(config.values.at("output_prefix").value<file::RelativePath>().str(), "session");
        EXPECT_EQ(config.values.at("filename").value<file::Filename>().path(), file::Path("recording"));
        EXPECT_FALSE(config.values.has("snapshot_added_setting"));
        EXPECT_EQ(config.defaults.at("output_prefix").value<file::RelativePath>().str(), "default");
        EXPECT_EQ(config.examples.at("output_prefix").value<file::RelativePath>().str(), "example");
        EXPECT_EQ(config.docs.at("output_prefix"), "prefix documentation");
        EXPECT_EQ(config.access.at("output_prefix"), AccessLevelType::PUBLIC);
        EXPECT_EQ(config.history.last().values.at("output_prefix").value<file::RelativePath>().str(), "session");
    });
    GlobalSettings::read([](const sprite::Map& current, const sprite::Map& configured) {
        EXPECT_EQ(current.at("output_prefix").value<file::RelativePath>().str(), "current");
        EXPECT_EQ(configured.at("output_prefix").value<file::RelativePath>().str(), "configured");
    });
    changes = 0;
    SETTING(output_prefix) = file::RelativePath("after rollback");
    EXPECT_EQ(changes, 1);
    GlobalSettings::unregister_callbacks(std::move(callback));
}

TEST(GlobalSettingsTests, SnapshotRollsBackLastOwnerUnlessCommitted) {
    for(bool commit : {false, true}) {
        SCOPED_TRACE(commit);
        SETTING(output_prefix) = file::RelativePath("before");
        CommandLine::instance().reset_settings({});
        CommandLine::instance().add_setting("output_prefix", "before");
        std::shared_ptr<GlobalSettings::Snapshot> pending;
        {
            auto before = GlobalSettings::read([](const Configuration& config) {
                return GlobalSettings::snapshot(config);
            });
            pending = before;
            SETTING(output_prefix) = file::RelativePath("changed");
            CommandLine::instance().reset_settings({});
            if(commit)
                before->commit();
        }
        EXPECT_EQ(READ_SETTING(output_prefix, file::RelativePath).str(), "changed");
        EXPECT_TRUE(CommandLine::instance().settings().empty());
        pending.reset();
        EXPECT_EQ(READ_SETTING(output_prefix, file::RelativePath).str(), commit ? "changed" : "before");
        ASSERT_EQ(CommandLine::instance().settings().size(), commit ? 0u : 1u);
        if(not commit) {
            EXPECT_EQ(CommandLine::instance().settings().front().name, "output_prefix");
            EXPECT_EQ(CommandLine::instance().settings().front().value, std::optional<std::string>("before"));
        }
    }
    CommandLine::instance().reset_settings({});
}

TEST(GlobalSettingsTests, SnapshotRollsBackDuringExceptionUnwinding) {
    SETTING(output_dir) = file::Path("before");
    EXPECT_THROW({
        auto before = GlobalSettings::read([](const Configuration& config) {
            return GlobalSettings::snapshot(config);
        });
        SETTING(output_dir) = file::Path("changed");
        throw std::runtime_error("conversion preparation failed");
    }, std::runtime_error);
    EXPECT_EQ(READ_SETTING(output_dir, file::Path), file::Path("before"));
}

TEST(GlobalSettingsTests, SnapshotRequiresSecureConfigurationContexts) {
    Configuration detached;
    auto* live = GlobalSettings::write([](Configuration& config) { return &config; });
    EXPECT_THROW(GlobalSettings::snapshot(*live), std::logic_error);
    auto before = GlobalSettings::read([&](const Configuration& config) {
        EXPECT_THROW(GlobalSettings::snapshot(detached), std::logic_error);
        return GlobalSettings::snapshot(config);
    });
    EXPECT_THROW(before->rollback(*live), std::logic_error);
    GlobalSettings::read([&](const Configuration&) {
        EXPECT_THROW(before->rollback(*live), std::logic_error);
    });
    GlobalSettings::read([&](const sprite::Map&, const sprite::Map&) {
        EXPECT_THROW(GlobalSettings::snapshot(*live), std::logic_error);
    });
    GlobalSettings::write([&](sprite::Map&, sprite::Map&) {
        EXPECT_THROW(GlobalSettings::snapshot(*live), std::logic_error);
        EXPECT_THROW(before->rollback(*live), std::logic_error);
    });
    GlobalSettings::write([&](Configuration& config) {
        EXPECT_THROW(before->rollback(detached), std::logic_error);
        EXPECT_NO_THROW(before->rollback(config));
    });
}

TEST(GlobalSettingsTests, UnduOperation) {
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
    });
    
    SETTING(test) = int(1);
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    SETTING(test) = int(123);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.values.at("test").value<int>(), 123);
    });
    
    GlobalSettings::write([](Configuration& config) {
        ASSERT_EQ(config.history.size(), 1u);
        EXPECT_EQ(config.undo(), std::make_optional(std::set<std::string>{"test"}));
    });

    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.values.at("test").value<int>(), 1);
    });
}

TEST(GlobalSettingsTests, HistoryCallbacksWaitForSettingsReaders) {
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
        config.values["test"] = int(1);
    });
    auto value = GlobalSettings::get("test");
    std::promise<void> started;
    auto ready = started.get_future();
    std::future<void> changed;

    GlobalSettings::read([&](const Configuration&) {
        changed = std::async(std::launch::async, [&] {
            started.set_value();
            value = int(2);
        });
        ready.wait();
        EXPECT_EQ(changed.wait_for(100ms), std::future_status::timeout);
    });
    changed.get();
    EXPECT_EQ(value.value<int>(), 2);
}

TEST(GlobalSettingsTests, ComplexUnduOperation) {
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
    });
    
    SETTING(test) = int(1);
    SETTING(map) = std::map<int, std::string>{{123, "hi"}};
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    SETTING(test) = int(12);
    SETTING(test) = int(1);
    SETTING(test) = int(12345);
    SETTING(map) = std::map<int, std::string>{{1,"hoi"}, {123, "hi i bims"}};
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.values.at("test").value<int>(), 12345);
        ASSERT_EQ((config.values.at("map").value<std::map<int, std::string>>()), (std::map<int, std::string>{{1,"hoi"}, {123, "hi i bims"}}));
    });
    
    GlobalSettings::write([](Configuration& config) {
        config.history.print();
        config.undo();
        config.history.print();
    });

    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.values.at("test").value<int>(), 1);
        ASSERT_EQ((config.values.at("map").value<std::map<int, std::string>>()), (std::map<int, std::string>{{123, "hi"}}));
    });
    
    /// ---- ANOTHER ROUND ----
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    SETTING(test) = int(12);
    SETTING(test) = int(1);
    SETTING(test) = int(123);
    SETTING(map) = std::map<int, std::string>{{1,"hoi"}, {123, "hi i bims"}};
    
    std::this_thread::sleep_for(merge_time_threshold);
    
    SETTING(test) = int(456);
    SETTING(map) = std::map<int, std::string>{{1,"hoi"}, {3,"hoi"}, {123, "hi i bims"}};
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.values.at("test").value<int>(), 456);
        ASSERT_EQ((config.values.at("map").value<std::map<int, std::string>>()), (std::map<int, std::string>{{1,"hoi"}, {3,"hoi"}, {123, "hi i bims"}}));
    });
    
    GlobalSettings::write([](Configuration& config) {
        config.undo();
    });

    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.values.at("test").value<int>(), 123);
        ASSERT_EQ((config.values.at("map").value<std::map<int, std::string>>()), (std::map<int, std::string>{{1,"hoi"}, {123, "hi i bims"}}));
    });
    
    GlobalSettings::write([](Configuration& config) {
        config.undo();
    });
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.values.at("test").value<int>(), 1);
        ASSERT_EQ((config.values.at("map").value<std::map<int, std::string>>()), (std::map<int, std::string>{{123, "hi"}}));
    });
}

TEST(GlobalSettingsTests, DoesNotMaintainSystemVariables) {
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
    });
    
    SETTING(test) = int(1);
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    SETTING(test) = int(1234);
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 1);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 1234);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1234);
    });
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    GlobalSettings::write([](Configuration& config) {
        config.values["test"] = int(2345);
    });
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 2);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1234);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 2345);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 2345);
    });
    
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        config.history.reset(AccessLevelType::LOAD);
    });
    
    SETTING(system) = int(1);
    SETTING(user) = int(2);
    SETTING(load) = int(3);
    SETTING(startup) = int(4);
    GlobalSettings::set_access_level("system", AccessLevelType::SYSTEM);
    GlobalSettings::set_access_level("user", AccessLevelType::PUBLIC);
    GlobalSettings::set_access_level("load", AccessLevelType::LOAD);
    GlobalSettings::set_access_level("startup", AccessLevelType::STARTUP);
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    SETTING(system) = int(0);
    SETTING(user) = int(5);
    SETTING(load) = int(10);
    SETTING(startup) = int(15);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 1);
        ASSERT_FALSE(config.history.historic_value_of("startup").has_value());
        ASSERT_FALSE(config.history.historic_value_of("system").has_value());
        ASSERT_EQ(config.history.historic_value_of("user")->value<int>(), 2);
        ASSERT_EQ(config.history.historic_value_of("load")->value<int>(), 3);
    });
}

TEST(GlobalSettingsTests, RemovesHistorySimple) {
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
    });
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 0u);
        ASSERT_TRUE(config.history.empty());
    });
    
    SETTING(test) = int(1);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 0); // initial values are not history
        ASSERT_TRUE(config.history.empty());
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_FALSE(config.history.historic_value_of("test").has_value());
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 1);
    });
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    SETTING(test) = int(1234);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 1);
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1234);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 1234);
    });
    
    /// UNDO
    GlobalSettings::write([](Configuration& config) {
        config.history.print();
        config.undo();
        config.history.print();
    });
    ///
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1);
        ASSERT_EQ(config.values.at("test").value<int>(), 1);
        ASSERT_EQ(config.history.size(), 0u);
        ASSERT_TRUE(config.history.empty());
    });
    
    /// REDO
    /// 1 | 2 | 3
    ///     ^
    /// 1 | 2 | 3
    ///         ^
    GlobalSettings::write([](Configuration& config) {
        config.history.print();
        EXPECT_EQ(config.redo(), std::make_optional(std::set<std::string>{"test"}));
        config.history.print();
    });
    ///
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 1u);
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1234);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 1234);
    });
}

TEST(GlobalSettingsTests, AddsInitialValuesAutomatically) {
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
    });
    
    SETTING(test) = int(1);
    
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        config.history.reset(AccessLevelType::PUBLIC);
    });
    
    SETTING(test) = int(1234);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 1); // initial values are not history
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1234);
        ASSERT_EQ(config.values.at("test").value<int>(), 1234);
    });
}

TEST(GlobalSettingsTests, DoesNotCrashWithEmptyHistory) {
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
    });
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 0u);
        ASSERT_TRUE(config.history.empty());
    });
    
    /// UNDO
    GlobalSettings::write([](Configuration& config) {
        config.history.print();
        config.undo();
        config.history.print();
    });
    ///
    
    SETTING(test) = int(1);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 0); // initial values are not history
        ASSERT_TRUE(config.history.empty());
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_FALSE(config.history.historic_value_of("test").has_value());
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 1);
    });
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    SETTING(test) = int(1234);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 1);
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1234);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 1234);
    });
    
    /// UNDO
    GlobalSettings::write([](Configuration& config) {
        config.history.print();
        config.undo();
        config.undo();
        config.undo();
        config.history.print();
    });
    ///
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1);
        ASSERT_EQ(config.values.at("test").value<int>(), 1);
        ASSERT_EQ(config.history.size(), 0u);
        ASSERT_TRUE(config.history.empty());
    });
    
    /// REDO
    /// 1 | 2 | 3
    ///     ^
    /// 1 | 2 | 3
    ///         ^
    GlobalSettings::write([](Configuration& config) {
        config.history.print();
        config.redo();
        config.history.print();
    });
    ///
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 1u);
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1234);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 1234);
    });
}

TEST(GlobalSettingsTests, RemovesHistory) {
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
    });
    
    SETTING(test) = int(1);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 0u);
        ASSERT_TRUE(config.history.empty());
    });
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    SETTING(test) = int(1234);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 1);
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1);
        
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1234);
        ASSERT_EQ(config.values.at("test").value<int>(), 1234);
    });
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    GlobalSettings::write([](Configuration& config) {
        config.values["test"] = int(2345);
    });
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 2);
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1234);
        
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 2345);
        ASSERT_EQ(config.values.at("test").value<int>(), 2345);
    });
    
    GlobalSettings::write([](Configuration& config) {
        config.history.clear();
    });
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 0u);
        ASSERT_TRUE(config.history.empty());
        ASSERT_EQ(config.history.last_changed("test"), std::nullopt);
        ASSERT_FALSE(config.history.last_value_of("test").has_value());
    });
    
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
    });
    
    /// initialize to 0
    SETTING(test) = int(0); // this is history + 0
    SETTING(unrelated) = std::string("init");
    
    /// add two history items for the same item and one unrelated
    std::this_thread::sleep_for(merge_time_threshold);
    GlobalSettings::write([](Configuration& config) {
        config.values["test"] = int(2345); // this is history + 1
    });
    std::this_thread::sleep_for(merge_time_threshold);
    GlobalSettings::write([](Configuration& config) {
        config.values["test"] = int(456); // this will be the current
    });
    std::this_thread::sleep_for(merge_time_threshold);
    GlobalSettings::write([](Configuration& config) {
        config.values["unrelated"] = std::string("ups");
    });
    
    GlobalSettings::read([](const Configuration& config) {
        config.history.print();
        ASSERT_EQ(config.history.size(), 3);
        // history zero ago
        ASSERT_EQ(config.history.last_changed("unrelated"), 0u);
        ASSERT_EQ(config.history.historic_value_of("unrelated")->value<std::string>(), "init");
        // history 1 ago
        ASSERT_EQ(config.history.last_changed("test"), 1u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 2345);
        
        // check current value
        ASSERT_EQ(config.values.at("unrelated").value<std::string>(), "ups");
        ASSERT_EQ(config.history.last_value_of("unrelated")->value<std::string>(), "ups");
        ASSERT_EQ(config.values.at("test").value<int>(), 456);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 456);
    });
    
    GlobalSettings::write([](Configuration& config) {
        config.history.print();
        config.undo();
        config.history.print();
    });
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 2);
        // history zero ago
        ASSERT_EQ(config.history.last_changed("unrelated"), 2);
        // history 1 ago
        ASSERT_EQ(config.history.last_changed("test"), 0u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 2345);
        
        // check current value
        ASSERT_EQ(config.values.at("unrelated").value<std::string>(), "init");
        ASSERT_EQ(config.values.at("test").value<int>(), 456);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 456);
    });
    
    GlobalSettings::write([](Configuration& config) {
        config.redo();
        config.history.print();
    });
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 3);
        // history zero ago
        ASSERT_EQ(config.history.last_changed("unrelated"), 0u);
        ASSERT_EQ(config.history.historic_value_of("unrelated")->value<std::string>(), "init");
        // history 1 ago
        ASSERT_EQ(config.history.last_changed("test"), 1u);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 2345);
        
        // check current value
        ASSERT_EQ(config.values.at("unrelated").value<std::string>(), "ups");
        ASSERT_EQ(config.values.at("test").value<int>(), 456);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 456);
        ASSERT_EQ(config.history.last_value_of("unrelated")->value<std::string>(), "ups");
    });
}

TEST(GlobalSettingsTests, MaintainsHistory) {
    /// reset history if any
    GlobalSettings::write([](Configuration& config) {
        GlobalSettings::reset();
        config.history.reset(AccessLevelType::PUBLIC);
    });
    
    SETTING(test) = int(1);
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    SETTING(test) = int(1234);
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 1);
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 1234);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 1234);
    });
    
    /// there is a timing where the values will go in the
    /// same history item instead of a new one
    std::this_thread::sleep_for(merge_time_threshold);
    
    GlobalSettings::write([](Configuration& config) {
        config.values["test"] = int(2345);
    });
    
    GlobalSettings::read([](const Configuration& config) {
        ASSERT_EQ(config.history.size(), 2);
        ASSERT_TRUE(config.history.last().values.has("test"));
        ASSERT_EQ(config.history.historic_value_of("test")->value<int>(), 1234);
        
        ASSERT_EQ(config.values.at("test").value<int>(), 2345);
        ASSERT_EQ(config.history.last_value_of("test")->value<int>(), 2345);
    });
}

}

// ---------------------------------------------------------------------------
// Extra copy-assignment correctness tests (added without modifying old ones)
// ---------------------------------------------------------------------------

TEST(UnresolvedStringPatternTest, CopyAssignment_StringViewsRemapped)
{
    using namespace cmn::pattern;

    constexpr std::string_view expr = "hello {foo} world {bar}";
    UnresolvedStringPattern src = UnresolvedStringPattern::prepare(expr);

    UnresolvedStringPattern dst;
    dst = src;   // copy-assign into non-empty object

    auto verify = [](const UnresolvedStringPattern& pat)
    {
        ASSERT_TRUE(pat.original);
        const char* base = pat.original->data();
        const char* end  = base + pat.original->size();

        std::function<void(const PreparedPattern&)> check_pattern;
        std::function<void(const Prepared&)>        check_prepared;

        check_pattern = [&](const PreparedPattern& p)
        {
            switch (p.type)
            {
                case PreparedPattern::SV:
                    ASSERT_GE(p.value.sv.data(), base);
                    ASSERT_LE(p.value.sv.data() + p.value.sv.size(), end);
                    break;

                case PreparedPattern::PREPARED:
                    check_prepared(*p.value.prepared);
                    break;

                case PreparedPattern::POINTER:
                    check_prepared(*p.value.ptr);
                    break;

                default:
                    break;
            }
        };

        check_prepared = [&](const Prepared& prep)
        {
            ASSERT_GE(prep.original.data(), base);
            ASSERT_LE(prep.original.data() + prep.original.size(), end);
            
            for (const auto& vec : prep.parameters)
                for (const auto& child : vec)
                    check_pattern(child);
        };

        for (const auto& top : pat.objects)
            check_pattern(top);
    };

    verify(src);
    verify(dst);
    ASSERT_NE(src.original->data(), dst.original->data());
}

TEST(UnresolvedStringPatternTest, CopyAssignment_SelfAssignmentNoOp)
{
    using namespace cmn::pattern;

    auto pattern = UnresolvedStringPattern::prepare("foo {bar}");
    const void* buffer_before = pattern.original->data();
    auto patterns_before = pattern.all_patterns;

    pattern = pattern;   // self-assignment

    ASSERT_EQ(buffer_before, pattern.original->data());
    ASSERT_EQ(patterns_before.size(), pattern.all_patterns.size());
    for (size_t i = 0; i < patterns_before.size(); ++i)
        ASSERT_EQ(patterns_before[i], pattern.all_patterns[i]);
}

TEST(UnresolvedStringPatternTest, CopyAssignment_ReplacesExistingResources)
{
    using namespace cmn::pattern;

    UnresolvedStringPattern first  = UnresolvedStringPattern::prepare("{foo}");
    const char* old_buf = first.original->data();

    UnresolvedStringPattern second = UnresolvedStringPattern::prepare("{bar}");
    first = second;   // overwrite old contents

    ASSERT_NE(first.original->data(), old_buf);
    ASSERT_EQ(first.objects.size(), second.objects.size());

    const char* base = first.original->data();
    const char* end  = base + first.original->size();

    for (const auto& obj : first.objects)
    {
        if (obj.type == PreparedPattern::SV)
        {
            ASSERT_GE(obj.value.sv.data(), base);
            ASSERT_LE(obj.value.sv.data() + obj.value.sv.size(), end);
        }
    }
}

TEST(UnresolvedStringPatternTest, QuotedArrayRemainsSingleLiteralSegment)
{
    using namespace cmn::pattern;

    constexpr std::string_view expr = "['a,b','c']";
    auto pattern = UnresolvedStringPattern::prepare(expr);
    gui::dyn::Context context;
    gui::dyn::State state;

    EXPECT_EQ(pattern.realize(context, state), expr);
    ASSERT_EQ(pattern.objects.size(), 1u);
    ASSERT_EQ(pattern.objects.front().type, PreparedPattern::SV);
    EXPECT_EQ(pattern.objects.front().value.sv, expr);
}

TEST(UnresolvedStringPatternTest, OwnedLiteralCopyAndMove)
{
    using namespace cmn::pattern;

    auto original = PreparedPattern::make_string("line\n");
    PreparedPattern copy(original);
    ASSERT_EQ(copy.type, PreparedPattern::STRING);
    EXPECT_NE(copy.value.str, original.value.str);
    EXPECT_EQ(copy, original);
    copy.value.str->append("copy");
    EXPECT_EQ(*original.value.str, "line\n");
    EXPECT_TRUE(original < copy);
    EXPECT_EQ(original.toStr(), "<line\n>");

    auto assigned = PreparedPattern::make_sv("view");
    assigned = original;
    EXPECT_NE(assigned.value.str, original.value.str);
    auto& assigned_alias = assigned;
    assigned = assigned_alias;
    EXPECT_EQ(*assigned.value.str, "line\n");

    auto* storage = assigned.value.str;
    PreparedPattern moved(std::move(assigned));
    EXPECT_EQ(assigned.type, PreparedPattern::NONE);
    EXPECT_EQ(moved.value.str, storage);
    copy = std::move(moved);
    EXPECT_EQ(moved.type, PreparedPattern::NONE);
    EXPECT_EQ(copy.value.str, storage);
    auto& copy_alias = copy;
    copy = std::move(copy_alias);
    EXPECT_EQ(*copy.value.str, "line\n");
    copy = PreparedPattern::make_sv("view");
    EXPECT_EQ(copy.type, PreparedPattern::SV);
    EXPECT_EQ(copy.value.sv, "view");
}

TEST(UnresolvedStringPatternTest, DecodedLiteralsSurviveCopyAndMove)
{
    using namespace cmn::pattern;

    for(const auto input : {R"(prefix '\n\u007bmissing\u007d\\n' suffix)",
                           R"(prefix {if:true:'\n\u007bmissing\u007d\\n':no} suffix)"})
    {
        SCOPED_TRACE(input);
        gui::dyn::Context context;
        gui::dyn::State state;
        UnresolvedStringPattern copy;
        {
            auto original = UnresolvedStringPattern::prepare(input);
            EXPECT_EQ(original.realize(context, state), "prefix \n{missing}\\n suffix");
            copy = original;
        }
        UnresolvedStringPattern moved(std::move(copy));
        EXPECT_EQ(moved.realize(context, state), "prefix \n{missing}\\n suffix");
        auto assigned = UnresolvedStringPattern::prepare(R"('old\n')");
        assigned = std::move(moved);
        EXPECT_EQ(assigned.realize(context, state), "prefix \n{missing}\\n suffix");
    }

    auto original = UnresolvedStringPattern::prepare(R"({value.'key\n'})");
    UnresolvedStringPattern copy(original);
    ASSERT_EQ(copy.objects.size(), 1u);
    ASSERT_EQ(copy.objects.front().type, PreparedPattern::PREPARED);
    const auto& subs = copy.objects.front().value.prepared->subs;
    ASSERT_EQ(subs.size(), 1u);
    ASSERT_EQ(subs.front().size(), 1u);
    ASSERT_EQ(subs.front().front().type, PreparedPattern::STRING);
    EXPECT_EQ(*subs.front().front().value.str, "key\n");
    EXPECT_NE(subs.front().front().value.str,
              original.objects.front().value.prepared->subs.front().front().value.str);
}

//
TEST(PreparseTest, Real) {
    std::string str = "{if:{not:{has_pred}}:{name}:{if:{equal:{at:0:{max_pred}}:{id}}:<green>{name}</green>:<red>{name}</red> <i>loc</i>[<c><nr>{at:0:{max_pred}}</nr>:<nr>{at:1:{max_pred}}</nr><i>%</i></c>]}}";
    
    using namespace cmn::pattern;
    using namespace gui::dyn;
    gui::dyn::Context context;
    gui::dyn::State state;
    
    context = {
        VarFunc("has_pred", [](const VarProps&) -> bool {
            return true;
        }),
        VarFunc("name", [](const VarProps&) -> std::string {
            return "Name";
        }),
        VarFunc("id", [](const VarProps&) -> track::Idx_t {
            return track::Idx_t(0);
        }),
        VarFunc("max_pred", [](const VarProps&) -> std::pair<track::Idx_t, float> {
            return {
                track::Idx_t(0), 0.5f
            };
        })
    };
    
    UnresolvedStringPattern result;
    {
        auto _result = UnresolvedStringPattern::prepare(str);
        std::string realized;
        EXPECT_NO_THROW((realized = _result.realize(context, state)));
        Print("Realized: ", realized);
        
        result = _result;
    }
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    Print("Realized: ", realized);
}

TEST(PreparseTest, ForLoop) {
    using namespace cmn::pattern;
    std::string str = "{for:{points}:punkt {i} }";
    auto result = UnresolvedStringPattern::prepare(str);
    Print(result);
    
    using namespace gui::dyn;
    Context context{
        VarFunc("points", [](const VarProps&) -> std::vector<Vec2> {
            return {Vec2(1,2), Vec2(3,4)};
        })
    };
    State state;
    
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    
    Print(no_quotes(realized));
}

TEST(PreparseTest, ForLoopUsesNumericIdx) {
    using namespace cmn::pattern;
    std::string str = "{for:{points}:{+:{index}:1}}";
    auto result = UnresolvedStringPattern::prepare(str);
    
    using namespace gui::dyn;
    Context context{
        VarFunc("points", [](const VarProps&) -> std::vector<int> {
            return {10, 20, 30};
        })
    };
    State state;
    
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    ASSERT_EQ(realized, "[1,2,3]");
}

TEST(PreparseTest, NestedForRestoresLoopScope) {
    using namespace cmn::pattern;
    std::string str = "{for:i:{outer}:{for:i:{inner}:{i}}-{i}-{index}}";
    auto result = UnresolvedStringPattern::prepare(str);
    
    using namespace gui::dyn;
    Context context{
        VarFunc("outer", [](const VarProps&) -> std::vector<int> {
            return {10, 20};
        }),
        VarFunc("inner", [](const VarProps&) -> std::vector<int> {
            return {1, 2};
        })
    };
    State state;
    
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    ASSERT_EQ(realized, "[[1,2]-10-0,[1,2]-20-1]");
}

TEST(PreparseTest, NestedForPublishesCounters) {
    using namespace cmn::pattern;
    std::string str = "{merge:{for:k:[0,1]:{for:j:[2,3]:[{k},{j}]}}}";
    auto result = UnresolvedStringPattern::prepare(str);
    
    using namespace gui::dyn;
    Context context{};
    State state;
    
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    ASSERT_EQ(realized, "[[0,2],[0,3],[1,2],[1,3]]");
}

TEST(PreparseTest, ForLoopRestoresPreexistingScopedVariables) {
    using namespace cmn::pattern;
    std::string str = "{for:i:[10,20]:{i}}|{i}|{index}";
    auto result = UnresolvedStringPattern::prepare(str);
    
    using namespace gui::dyn;
    Context context{};
    State state;
    auto handler = std::make_shared<CurrentObjectHandler>();
    handler->set_variable_value("i", "outer_i");
    handler->set_variable_value("index", "outer_idx");
    state._current_object_handler = std::weak_ptr(handler);
    
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    ASSERT_EQ(realized, "[10,20]|outer_i|outer_idx");
}

TEST(PreparseTest, CachedLoopVariablesRefreshAfterMutation) {
    using namespace gui::dyn;
    
    Context context{};
    State state;
    auto handler = std::make_shared<CurrentObjectHandler>();
    state._current_object_handler = std::weak_ptr(handler);
    
    std::string realized;
    
    handler->set_variable_value("i", "10");
    handler->set_variable_value("index", "0");
    EXPECT_NO_THROW((realized = parse_text("{i}:{index}", context, state)));
    ASSERT_EQ(realized, "10:0");
    
    // Must not reuse stale cached values from the previous evaluation.
    handler->set_variable_value("i", "20");
    handler->set_variable_value("index", "1");
    EXPECT_NO_THROW((realized = parse_text("{i}:{index}", context, state)));
    ASSERT_EQ(realized, "20:1");
}

TEST(PreparseTest, CachedLoopVariablesRefreshAcrossScopes) {
    using namespace gui::dyn;
    
    Context context{};
    State state;
    auto handler = std::make_shared<CurrentObjectHandler>();
    state._current_object_handler = std::weak_ptr(handler);
    handler->set_variable_value("i", "global");
    
    std::string realized;
    
    {
        auto scope = handler->scope();
        scope.set("i", "10");
        EXPECT_NO_THROW((realized = parse_text("{i}", context, state)));
        ASSERT_EQ(realized, "10");
    }
    
    EXPECT_NO_THROW((realized = parse_text("{i}", context, state)));
    ASSERT_EQ(realized, "global");
    
    {
        auto scope = handler->scope();
        scope.set("i", "20");
        EXPECT_NO_THROW((realized = parse_text("{i}", context, state)));
        ASSERT_EQ(realized, "20");
    }
}

TEST(PreparseTest, ScopedLoopVariablesDoNotBumpGlobalVersion) {
    using namespace gui::dyn;
    
    auto handler = std::make_shared<CurrentObjectHandler>();
    handler->set_variable_value("stable", "1");
    const auto global_before = handler->variable_values_version();
    
    {
        auto scope = handler->scope();
        scope.set("i", "10");
        scope.set("index", "0");
    }
    
    ASSERT_EQ(handler->variable_values_version(), global_before);
    ASSERT_GT(handler->scoped_variable_values_version(), 1u);
}

TEST(PreparseTest, ScopedVariableSnapshotsRestoreIntoAnotherHandler) {
    using namespace gui::dyn;

    Context context{};
    State source_state;
    auto source_handler = std::make_shared<CurrentObjectHandler>();
    source_state._current_object_handler = std::weak_ptr(source_handler);

    CurrentObjectHandler::ScopedVariableSnapshot snapshot;
    {
        auto outer = source_handler->scope();
        outer.set("item", "outer");

        auto inner = source_handler->scope();
        inner.set("item", "inner");
        inner.set("index", "7");

        snapshot = source_handler->capture_scoped_variable_values();
        EXPECT_EQ(parse_text("{item}:{index}", context, source_state), "inner:7");
    }

    State restored_state;
    auto restored_handler = std::make_shared<CurrentObjectHandler>();
    restored_handler->set_variable_value("stable", "kept");
    restored_handler->restore_scoped_variable_values(snapshot);
    restored_state._current_object_handler = std::weak_ptr(restored_handler);

    EXPECT_EQ(parse_text("{item}:{index}", context, restored_state), "inner:7");
    EXPECT_EQ(parse_text("{stable}", context, restored_state), "kept");
}

TEST(PreparseTest, RestoringScopedVariableSnapshotsInvalidatesPreparedCache) {
    using namespace gui::dyn;

    Context context{};
    State state;
    auto handler = std::make_shared<CurrentObjectHandler>();
    state._current_object_handler = std::weak_ptr(handler);
    auto pattern = cmn::pattern::UnresolvedStringPattern::prepare("{item}");

    CurrentObjectHandler::ScopedVariableSnapshot first_snapshot;
    {
        auto scope = handler->scope();
        scope.set("item", "alpha");
        first_snapshot = handler->capture_scoped_variable_values();
    }

    CurrentObjectHandler::ScopedVariableSnapshot second_snapshot;
    {
        auto scope = handler->scope();
        scope.set("item", "beta");
        second_snapshot = handler->capture_scoped_variable_values();
    }

    handler->restore_scoped_variable_values(first_snapshot);
    EXPECT_EQ(pattern.realize(context, state), "alpha");

    const auto version_after_first = handler->scoped_variable_values_version();
    handler->restore_scoped_variable_values(second_snapshot);
    EXPECT_GT(handler->scoped_variable_values_version(), version_after_first);
    EXPECT_EQ(pattern.realize(context, state), "beta");
}

TEST(PreparseTest, ExtendedForLoop) {
    using namespace cmn::pattern;
    std::string str = "{for:{points}:{addVector:{screen_center}:{mulVector:{i}:{bg_scale}}:[1,1]}}";
    auto result = UnresolvedStringPattern::prepare(str);
    Print(result);
    
    using namespace gui::dyn;
    Context context{
        VarFunc("points", [](const VarProps&) -> std::vector<Vec2> {
            return {Vec2(1,2), Vec2(3,4)};
        }),
        VarFunc("screen_center", [](const VarProps&) -> Vec2 {
            return Vec2(5,5);
        }),
        VarFunc("bg_scale", [](const VarProps&) -> float {
            return 5;
        })
    };
    State state;
    
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    
    Print(no_quotes(realized));
    ASSERT_EQ(realized, "[[11,16],[21,26]]");
    
    state = {};
    
    /// test empty arrays
    context.variables["points"] = VarFunc("points", [](const VarProps&) -> std::vector<Vec2> {
        return {};
    }).second;
    
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    
    Print(no_quotes(realized));
    ASSERT_EQ(realized, "[]");
}

TEST(PreparseTest, SubItems) {
    using namespace cmn::pattern;
    std::string str = "{size.x}";
    auto result = UnresolvedStringPattern::prepare(str);
    Print(result);
    
    using namespace gui::dyn;
    Context context{
        VarFunc("size", [](const VarProps&) -> Vec2 {
            return Vec2(1024,768);
        })
    };
    State state;
    
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    
    Print(no_quotes(realized));
    
    ASSERT_EQ(realized, "1024");
}

TEST(PreparseTest, SubItemsExtended) {
    using namespace cmn::pattern;
    std::string str = "{video_size} {dec:3:{*:{video_size.x}:{global.cm_per_pixel}}}";
    auto result = UnresolvedStringPattern::prepare(str);
    Print(result);
    
    using namespace gui::dyn;
    SETTING(cm_per_pixel) = Float2_t(1);
    Context context{
        VarFunc("video_size", [](const VarProps&) -> Vec2 {
            return Vec2(1024,768);
        }),
        VarFunc("points", [](const VarProps&) -> std::vector<Vec2> {
            return {Vec2(1,2),Vec2(3,4)};
        })
    };
    State state;
    
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    
    Print(no_quotes(realized));
    
    ASSERT_EQ(realized, "[1024,768] 1024");
}

TEST(PreparseTest, VideoInfoFields) {
    const VideoInfo info{
        .resolution = Size2(640, 480),
        .length = 120_f,
        .current_frame_index = 7_f
    };

    using namespace gui::dyn;
    Context context{
        VarFunc("video", [&info](const VarProps&) -> const VideoInfo& {
            return info;
        })
    };
    State state;
    auto pattern = cmn::pattern::UnresolvedStringPattern::prepare(
        "{video.current_frame_index}/{video.length} "
        "{at:0:{video.resolution}}x{at:1:{video.resolution}}");

    EXPECT_EQ(pattern.realize(context, state), "7/120 640x480");
}

TEST(PreparseTest, EmptyConditionsInIf) {
    using namespace cmn::pattern;
    
    auto str = "{if:{global.gui_show_selections}:'string':}";
    auto result = UnresolvedStringPattern::prepare(str);
    
    Print(result);
    
    using namespace gui::dyn;

    {
        SETTING(gui_show_selections) = true;

        Context context{};
        State state;
        
        std::string realized;
        EXPECT_NO_THROW((realized = result.realize(context, state)));
        
        Print(no_quotes(realized));
        
        ASSERT_EQ(realized, "string");
    }

    {
        SETTING(gui_show_selections) = false;

        Context context{};
        State state;
        
        std::string realized;
        EXPECT_NO_THROW((realized = result.realize(context, state)));
        
        Print(no_quotes(realized));
        
        ASSERT_EQ(realized, "");
    }
}

TEST(PreparseTest, SpecialCase) {
    using namespace cmn::pattern;
    
    auto str = "{if:{global.gui_show_selections}:'<sym>☑</sym> ':'<sym>☐</sym> <gray>'}Selection Circles{if:{global.gui_show_selections}:'':</gray>}";
    auto result = UnresolvedStringPattern::prepare(str);
    
    Print(result);
    
    using namespace gui::dyn;
    SETTING(gui_show_selections) = true;
    Context context{};
    State state;
    
    std::string realized;
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    
    Print(no_quotes(realized));
    
    ASSERT_EQ(realized, "<sym>☑</sym> Selection Circles");
}

TEST(PreparseTest, JSONPreparse) {
    /// we need to find all the variables / parsing hierarchy and set it in binary
    /// in the end this returns a string (which can then be parsed into whatever)
    /// so we will also need an output type at some point...
    using namespace cmn::pattern;
    std::string str = "hi {if:{cond}:hier ist noch {was} eingelassen:{var}}";
    auto result = UnresolvedStringPattern::prepare(str);
    
    std::stringstream ss;
    
    for(auto& word : result.objects) {
        /*std::visit([&](auto&& obj){
            output_object(ss, std::forward<std::decay_t<decltype(obj)>>(obj));
        }, word);*/
        ss << word.toStr();
    }
    Print("result: ", ss.str());
    
    gui::dyn::Context context;
    gui::dyn::State state;
    
    std::string realized;
    EXPECT_THROW((realized = result.realize(context, state)), std::exception);
    
    using namespace gui::dyn;
    bool condition = true;
    context = {
        VarFunc("cond", [&condition](const VarProps&) -> bool {
            return condition;
        }),
        VarFunc("was", [](const VarProps&) -> std::string {
            return "text";
        })
    };
    
    state = {};
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    Print("Realized#1: ", realized);
    
    ASSERT_EQ(realized, "hi hier ist noch text eingelassen");
    
    condition = false;
    state = {};
    EXPECT_THROW((realized = result.realize(context, state)), std::exception);
    
    context = {
        VarFunc("cond", [](const VarProps&) -> bool {
            return false;
        }),
        VarFunc("was", [](const VarProps&) -> std::string {
            return "text";
        }),
        VarFunc("var", [](const VarProps&) -> std::string {
            return "variable resolved";
        })
    };
    
    state = {};
    EXPECT_NO_THROW((realized = result.realize(context, state)));
    
    Print("Realized#2: ", realized);
    ASSERT_EQ(realized, "hi variable resolved");
    
    using clock = std::chrono::high_resolution_clock;
    auto start = clock::now();
    const size_t samples = 1000;
    for(size_t i = 0; i < samples; ++i) {
        realized = result.realize(context, state);
    }
    auto end = clock::now();
    auto elapsed_us = (double)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / double(samples);
    Print("spent ", elapsed_us, "us / parse");
    
    state = {};
    Print("parse_text result: ", parse_text(str, context, state));
    
    start = clock::now();
    for(size_t i = 0; i < samples; ++i) {
        realized = parse_text(str, context, state);
    }
    end = clock::now();
    elapsed_us = (double)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / double(samples);
    Print("spent ", elapsed_us, "us / parse");
}

using namespace cmn::pattern;
// Helper: make a Prepared with a given name (unique "original")
static Prepared* make_prepared(const char* label) {
    auto* p = new Prepared;
    p->original = label;
    return p;
}

TEST(UnresolvedStringPatternTest, CopyAssignmentDeepCopiesAndFixesPointers) {
    UnresolvedStringPattern a;

    // Step 1: Add a PREPARED pattern to a
    auto* prepA = make_prepared("A");
    a.all_patterns.push_back(prepA);
    auto prepPatternA = PreparedPattern::make_prepared(prepA);
    a.objects.push_back(prepPatternA);

    // Step 2: Add a POINTER pattern (points to prepA)
    auto pointerPatternA = PreparedPattern::make_pointer(prepA);
    a.objects.push_back(pointerPatternA);

    // Step 3: Do the copy assignment
    UnresolvedStringPattern b;
    b = a;

    // --- TESTS ---

    // 1. all_patterns are deep-copied, not shared
    ASSERT_EQ(a.all_patterns.size(), b.all_patterns.size());
    ASSERT_NE(a.all_patterns[0], b.all_patterns[0]);
    ASSERT_EQ(a.all_patterns[0]->original, b.all_patterns[0]->original);

    // 2. PREPARED pattern in b points to b's Prepared, not a's
    ASSERT_EQ(b.objects[0].type, PreparedPattern::PREPARED);
    ASSERT_EQ(b.objects[0].value.prepared, b.all_patterns[0]);

    // 3. POINTER pattern in b also points to b's Prepared, not a's
    ASSERT_EQ(b.objects[1].type, PreparedPattern::POINTER);
    ASSERT_EQ(b.objects[1].value.ptr, b.all_patterns[0]);
    ASSERT_NE(b.objects[1].value.ptr, a.all_patterns[0]);

    // 4. Changing b's Prepared does not affect a's
    b.all_patterns[0]->original = "B-CHANGED";
    ASSERT_EQ(b.all_patterns[0]->original, "B-CHANGED");
    ASSERT_EQ(a.all_patterns[0]->original, "A");

    // 5. Changing a's Prepared does not affect b's
    a.all_patterns[0]->original = "A-CHANGED";
    ASSERT_EQ(a.all_patterns[0]->original, "A-CHANGED");
    ASSERT_EQ(b.all_patterns[0]->original, "B-CHANGED");
}

namespace {

void verify_string_views_point_into_original(const UnresolvedStringPattern& pattern)
{
    ASSERT_TRUE(pattern.original);
    const char* const base = pattern.original->data();
    const char* const end = base + pattern.original->size();

    std::function<void(const PreparedPattern&)> check_pattern;
    std::function<void(const Prepared&)> check_prepared;

    check_pattern = [&](const PreparedPattern& pat)
    {
        switch (pat.type)
        {
            case PreparedPattern::CHAR:
                break;
            case PreparedPattern::SV:
                ASSERT_GE(pat.value.sv.data(), base);
                ASSERT_LE(pat.value.sv.data() + pat.value.sv.size(), end);
                break;

            case PreparedPattern::STRING:
                ASSERT_NE(pat.value.str, nullptr);
                break;

            case PreparedPattern::PREPARED:
                check_prepared(*pat.value.prepared);
                break;

            case PreparedPattern::POINTER:
                check_prepared(*pat.value.ptr);
                break;

            default:
                FAIL() << "Unknown PreparedPattern type";
        }
    };

    check_prepared = [&](const Prepared& prep)
    {
        ASSERT_GE(prep.original.data(), base);
        ASSERT_LE(prep.original.data() + prep.original.size(), end);

        for (const auto& param_vec : prep.parameters)
            for (const auto& child : param_vec)
                check_pattern(child);

        for (const auto& sub_vec : prep.subs)
            for (const auto& child : sub_vec)
                check_pattern(child);
    };

    for (const auto& obj : pattern.objects)
        check_pattern(obj);
}

void verify_prepared_patterns_are_owned(const UnresolvedStringPattern& pattern)
{
    std::unordered_set<const Prepared*> owned(pattern.all_patterns.begin(), pattern.all_patterns.end());

    std::function<void(const PreparedPattern&)> check_pattern;
    std::function<void(const Prepared&)> check_prepared;

    check_pattern = [&](const PreparedPattern& pat)
    {
        switch (pat.type)
        {
            case PreparedPattern::SV:
                break;

            case PreparedPattern::STRING:
                ASSERT_NE(pat.value.str, nullptr);
                break;

            case PreparedPattern::PREPARED:
                ASSERT_TRUE(owned.contains(pat.value.prepared));
                check_prepared(*pat.value.prepared);
                break;

            case PreparedPattern::POINTER:
                ASSERT_TRUE(owned.contains(pat.value.ptr));
                check_prepared(*pat.value.ptr);
                break;

            default:
                FAIL() << "Unknown PreparedPattern type";
        }
    };

    check_prepared = [&](const Prepared& prep)
    {
        for (const auto& param_vec : prep.parameters)
            for (const auto& child : param_vec)
                check_pattern(child);

        for (const auto& sub_vec : prep.subs)
            for (const auto& child : sub_vec)
                check_pattern(child);
    };

    for (const auto& obj : pattern.objects)
        check_pattern(obj);
}

} // namespace

// ---------------------------------------------------------------------------
// Verify that all string_views stored in PreparedPattern::SV refer to the
// internal `original` buffer of their owning UnresolvedStringPattern object,
// both before and after a deep copy.
// ---------------------------------------------------------------------------
TEST(UnresolvedStringPatternTest, SVStringViewsPointIntoOriginal)
{
    using namespace cmn::pattern;

    // Build a reasonably complex pattern containing several string‑views.
    constexpr std::string_view expr = "hi {foo} and {if:{cond}:'bar':'baz'}!";
    auto pattern = UnresolvedStringPattern::prepare(expr);

    // 1) Original pattern
    verify_string_views_point_into_original(pattern);

    // 2) After a deep copy – every SV must now point *into the copy’s* buffer.
    UnresolvedStringPattern copy = pattern;
    verify_string_views_point_into_original(copy);

    // Finally, make sure the two buffers are distinct so the above checks
    // really exercised different memory regions.
    ASSERT_NE(pattern.original->data(), copy.original->data());
}

TEST(UnresolvedStringPatternTest, CopyAssignmentRemapsStringViewsInsideSubs)
{
    using namespace cmn::pattern;

    constexpr std::string_view expr =
        "{if:{global.gui_show_selections}:'<sym>☑</sym> ':'<sym>☐</sym> <gray>'}"
        "Selection Circles"
        "{if:{global.gui_show_selections}:'':</gray>}";

    auto source = UnresolvedStringPattern::prepare(expr);
    UnresolvedStringPattern copy = source;

    verify_string_views_point_into_original(source);
    verify_string_views_point_into_original(copy);

    ASSERT_NE(source.original->data(), copy.original->data());
}

TEST(UnresolvedStringPatternTest, PrepareTracksPreparedPatternsInsideSubs)
{
    using namespace cmn::pattern;

    auto pattern = UnresolvedStringPattern::prepare("{foo.{bar}}");

    ASSERT_EQ(pattern.objects.size(), 1u);
    ASSERT_EQ(pattern.objects[0].type, PreparedPattern::PREPARED);

    auto* top = pattern.objects[0].value.prepared;
    ASSERT_NE(top, nullptr);
    ASSERT_EQ(top->subs.size(), 1u);
    ASSERT_EQ(top->subs[0].size(), 1u);
    ASSERT_EQ(top->subs[0][0].type, PreparedPattern::PREPARED);

    verify_prepared_patterns_are_owned(pattern);
}

// ---------------------------------------------------------------------------
// Ensure copy‑assignment fixes POINTERs that appear multiple times
// (e.g., duplicates inside nested parameters) without triggering assertions.
// ---------------------------------------------------------------------------
TEST(UnresolvedStringPatternTest, CopyAssignmentFixesNestedPointers)
{
    using namespace cmn::pattern;

    // Pattern with duplicate {foo} occurrences nested inside an {if:…} construct
    const std::string expr = "{if:{cond}:{foo}:{foo}}";
    auto original = UnresolvedStringPattern::prepare(expr);

    // Perform copy‑assignment
    UnresolvedStringPattern copy = original;

    const char* base = copy.original->data();
    const char* end  = base + copy.original->size();
    
    // Collect Prepared* sets for quick membership checks
    std::unordered_set<const Prepared*> orig_set(original.all_patterns.begin(),
                                                 original.all_patterns.end());
    std::unordered_set<const Prepared*> copy_set(copy.all_patterns.begin(),
                                                 copy.all_patterns.end());

    // Helper lambdas to walk the pattern tree and verify pointers
    std::function<void(const PreparedPattern&)> check_pattern;
    std::function<void(const Prepared&)>        check_prepared;

    check_pattern = [&](const PreparedPattern& pat)
    {
        switch (pat.type)
        {
            case PreparedPattern::POINTER:
                // POINTERs in the copy must point into the copy’s pool,
                // and must *not* alias any original Prepared*.
                ASSERT_TRUE(copy_set.contains(pat.value.ptr));
                ASSERT_FALSE(orig_set.contains(pat.value.ptr));
                check_prepared(*pat.value.ptr);
                break;

            case PreparedPattern::PREPARED:
                ASSERT_TRUE(copy_set.contains(pat.value.prepared));
                ASSERT_FALSE(orig_set.contains(pat.value.prepared));
                check_prepared(*pat.value.prepared);
                break;

            case PreparedPattern::SV:
            default:
                break;
        }
    };

    check_prepared = [&](const Prepared& prep)
    {
        ASSERT_GE(prep.original.data(), base);
        ASSERT_LE(prep.original.data() + prep.original.size(), end);
        
        for (const auto& vec : prep.parameters)
            for (const auto& child : vec)
                check_pattern(child);
    };

    for (const auto& obj : copy.objects)
        check_pattern(obj);
}


TEST(UnresolvedStringPatternTest, SelfAssignmentNoLeakNoCrash) {
    UnresolvedStringPattern a;
    auto* prepA = make_prepared("A");
    a.all_patterns.push_back(prepA);
    auto prepPatternA = PreparedPattern::make_prepared(prepA);
    a.objects.push_back(prepPatternA);

    // Self-assignment should not crash or leak
    a = a;
    ASSERT_EQ(a.all_patterns.size(), 1);
    ASSERT_EQ(a.objects.size(), 1);
    ASSERT_EQ(a.objects[0].type, PreparedPattern::PREPARED);
    ASSERT_EQ(a.objects[0].value.prepared, a.all_patterns[0]);
}

TEST(ConversionTest, FoiInfoSupportsRuntimeLookupAndJsonSerialization) {
    constexpr auto expected = track::FOI::info<track::FOI::lost_2_fish>();
    static_assert(expected.name == track::FOI::lost_2_fish);

    const std::function<glz::generic(const std::string&)> lookup = [](const std::string& name) {
        return track::FOI::dyn_info(name).to_json();
    };
    const std::string name(track::FOI::lost_2_fish);
    const auto json = lookup(name);
    const auto& fields = json.get_object();
    EXPECT_EQ(fields.at("name").get_string(), expected.name);
    EXPECT_EQ(fields.at("symbol").get_string(), expected.symbol);
    EXPECT_EQ(fields.at("tooltip").get_string(), expected.tooltip);
}

TEST(ConversionTest, VideoInfoSerializesAllFields) {
    const std::vector<file::Path> source{"recording-1.mp4", "recording-2.mp4"};
    const VideoInfo info{
        .base = file::PathArray::from_file("shoal.pv"),
        .mp4_source = file::PathArray::from_files(source),
        .resolution = Size2(640, 480),
        .framerate = 25,
        .finite = true,
        .length = 120_f,
        .current_frame_index = 7_f,
        .relative_to_recorded_project = file::PathArray::from_expression("../media/recording-%d.mp4")
    };

    const auto serialized = glz::write_json(info);
    ASSERT_TRUE(serialized.has_value());
    glz::generic reflected;
    ASSERT_EQ(glz::read_json(reflected, serialized.value()), glz::error_code::none);

    for(const auto& json : {info.to_json(), reflected}) {
        const auto& fields = json.get_object();
        ASSERT_EQ(fields.size(), 8u);
        ASSERT_TRUE(fields.at("base").is_array());
        const auto& base = fields.at("base").get_array();
        ASSERT_EQ(base.size(), 1u);
        EXPECT_EQ(base.front().get_string(), "shoal.pv");
        ASSERT_TRUE(fields.at("mp4_source").is_array());
        const auto& original = fields.at("mp4_source").get_array();
        ASSERT_EQ(original.size(), source.size());
        EXPECT_EQ(original[0].get_string(), source[0].str());
        EXPECT_EQ(original[1].get_string(), source[1].str());
        ASSERT_TRUE(fields.at("relative_to_recorded_project").is_string());
        EXPECT_EQ(fields.at("relative_to_recorded_project").get_string(), "../media/recording-%d.mp4");
        const auto& resolution = fields.at("resolution").get_array();
        ASSERT_EQ(resolution.size(), 2u);
        EXPECT_DOUBLE_EQ(resolution[0].get_number(), 640);
        EXPECT_DOUBLE_EQ(resolution[1].get_number(), 480);
        EXPECT_DOUBLE_EQ(fields.at("framerate").get_number(), 25);
        EXPECT_TRUE(fields.at("finite").get_boolean());
        EXPECT_DOUBLE_EQ(fields.at("length").get_number(), 120);
        EXPECT_DOUBLE_EQ(fields.at("current_frame_index").get_number(), 7);
    }
}

TEST(ConversionTest, VideoInfoPreservesInvalidFrames) {
    const VideoInfo info{};
    const auto serialized = glz::write_json(info);
    ASSERT_TRUE(serialized.has_value());
    glz::generic reflected;
    ASSERT_EQ(glz::read_json(reflected, serialized.value()), glz::error_code::none);

    for(const auto& json : {info.to_json(), reflected}) {
        const auto& fields = json.get_object();
        ASSERT_EQ(fields.size(), 8u);
        EXPECT_TRUE(fields.at("relative_to_recorded_project").is_null());
        ASSERT_TRUE(fields.at("mp4_source").is_array());
        EXPECT_TRUE(fields.at("mp4_source").get_array().empty());
        EXPECT_TRUE(fields.at("length").is_null());
        EXPECT_TRUE(fields.at("current_frame_index").is_null());
        EXPECT_DOUBLE_EQ(fields.at("framerate").get_number(), 0);
        EXPECT_FALSE(fields.at("finite").get_boolean());
    }
}

TEST(ConversionTest, TypedSettingsAcceptQuotedAndBareValues) {
    const auto check = []<typename T>(const std::string& input, const T& expected) {
        for(const auto& text : {input, Meta::toStr(input), "'" + input + "'"}) {
            SCOPED_TRACE(::testing::Message() << Meta::name<T>() << ": " << text);
            EXPECT_NO_THROW({ EXPECT_EQ(Meta::fromStr<T>(text), expected); });
            for(const bool command_line : {false, true}) {
                SCOPED_TRACE(::testing::Message() << Meta::name<T>() << ": " << text
                    << (command_line ? " (command line)" : " (settings file)"));
                sprite::Map values;
                if constexpr(std::is_same_v<T, bool>)
                    values["value"] = not expected;
                else
                    values["value"] = T{};
                if(command_line) {
                    CommandLine command;
                    command.add_setting("value", text);
                    EXPECT_NO_THROW(command.load_settings(values));
                } else {
                    EXPECT_NO_THROW(GlobalSettings::load_from_string("value = " + text + "\n", {
                        .access = AccessLevelType::SYSTEM, .target = &values
                    }));
                }
                EXPECT_EQ(values.at("value").value<T>(), expected);
            }
        }
    };
    check("poses", track::detect::ObjectDetectionFormat::poses);
    check("yolo", track::detect::ObjectDetectionType_t{track::detect::ObjectDetectionType::yolo});
    check("long text", std::string("long text"));
    check("42", int{42});
    check("42", uint32_t{42});
    check("1.25", float{1.25});
    check("1.25", double{1.25});
    check("true", true);
    check("false", false);
    check("42", std::optional<int>{42});
    check("1.25", std::optional<double>{1.25});
    check("true", std::optional<bool>{true});
}

TEST(ConversionTest, NestedValuesDecodeQuotedLeavesOnce) {
    const auto check = []<typename T>(const std::string& input, const T& expected) {
        for(const auto& text : {input, Meta::toStr(expected), glz::write_json(cvt2json(expected)).value()}) {
            SCOPED_TRACE(::testing::Message() << Meta::name<T>() << ": " << text);
            EXPECT_NO_THROW({ EXPECT_EQ(Meta::fromStr<T>(text), expected); });
        }
    };
    check(R"(["42",'7',0])", std::vector<int>{42, 7, 0});
    check(R"(["1.25",'2.5'])", std::array<double, 2>{1.25, 2.5});
    check(R"(["42",'7'])", std::set<int>{7, 42});
    check(R"(["42","true"])", std::pair<int, bool>{42, true});
    check(R"(["42","1.25","false"])", std::tuple<int, double, bool>{42, 1.25, false});
    check(R"({"1":["42",null],"2":["7"]})",
          std::optional{std::map<int, std::vector<std::optional<int>>>{{1, {42, std::nullopt}}, {2, {7}}}});
    check(R"(["42","true","null","[1,2]","\"quoted\"","\\n","\\u0041"])",
          std::vector<std::string>{"42", "true", "null", "[1,2]", R"("quoted")", R"(\n)", R"(\u0041)"});
    check(R"([null,"null",""])", std::vector<std::optional<std::string>>{std::nullopt, "null", ""});
    check(R"("\u0034\u0032")", int{42});
    //check(R"("\"42\"")", int{42});
    //check(R"("'42'")", int{42});
    //check(R"("'1.25'")", double{1.25});
}

TEST(ConversionTest, TypedSettingsPreserveJsonValues) {
    const auto check = []<typename T>(const T& expected) {
        const auto text = Meta::toStr(expected);
        SCOPED_TRACE(::testing::Message() << Meta::name<T>() << ": " << text);
        EXPECT_NO_THROW({ EXPECT_EQ(Meta::fromStr<T>(text), expected); });
        sprite::Map original, loaded;
        original["value"] = expected;
        if constexpr(std::is_same_v<T, bool>)
            loaded["value"] = not expected;
        else
            loaded["value"] = T{};
        glz::generic document = glz::generic::object_t{};
        document["value"] = original.at("value").get().to_json();
        const auto json = glz::write_json(document).value();
        SCOPED_TRACE(::testing::Message() << Meta::name<T>() << ": " << json);
        ASSERT_NO_THROW(sprite::parse_values(sprite::MapSource::CMD, loaded, json, nullptr, {}, {}));
        EXPECT_EQ(loaded.at("value").value<T>(), expected);
    };
    check(track::detect::ObjectDetectionFormat::poses);
    check(track::detect::ObjectDetectionType_t{track::detect::ObjectDetectionType::yolo});
    check(std::vector<track::detect::ObjectDetectionFormat::Class>{track::detect::ObjectDetectionFormat::poses});
    check(std::map<std::string, track::detect::ObjectDetectionFormat::Class>{{"format", track::detect::ObjectDetectionFormat::poses}});
    check(std::string(R"("long text")"));
    check(int{-42});
    check(double{1.25});
    check(true);
    check(false);
    check(std::optional<int>{42});
    check(std::vector<std::optional<double>>{1.25, std::nullopt});
    check(std::vector<std::string>{"42", "true", "null", "[1,2]", R"("quoted")", R"(\n)", R"(\u0041)"});
    check(std::map<std::string, std::optional<std::string>>{{"text", "null"}, {"absent", std::nullopt}});
    check(std::map<std::string, file::Path>{{"path", file::Path(R"("fish")")}});
}

TEST(ConversionTest, InvalidIdentityJsonRoundTrips) {
    const track::Idx_t invalid;
    EXPECT_EQ(Meta::fromStr<track::Idx_t>(glz::write_json(invalid.to_json()).value()), invalid);
}

using KeypointNamesRoundTripTest = ::testing::TestWithParam<track::detect::KeypointNames>;

TEST(KeypointNamesTest, LooksUpSparseIndicesWithoutChangingNames) {
    const track::detect::KeypointNames names{.names = std::map<size_t, std::string>{{2, "nose"}, {10, "tail"}}};
    EXPECT_EQ(names.name(2), std::optional<std::string>{"nose"});
    EXPECT_EQ(names.name(10), std::optional<std::string>{"tail"});
    EXPECT_EQ(names.name(0), std::nullopt);
    EXPECT_EQ(names.name(3), std::nullopt);
    EXPECT_EQ(names.name(11), std::nullopt);
    EXPECT_EQ(names.names->size(), 2u);
    EXPECT_EQ(track::detect::KeypointNames{}.name(0), std::nullopt);
}

TEST(KeypointNamesTest, FromStrAcceptsStringLiterals) {
    using track::detect::KeypointNames;
    const KeypointNames empty{.names = std::map<size_t, std::string>{}};
    const KeypointNames contiguous{.names = std::map<size_t, std::string>{{0, "nose"}, {1, "tail"}}};
    const KeypointNames sparse{.names = std::map<size_t, std::string>{{2, "nose"}, {10, "tail"}}};

    EXPECT_EQ(KeypointNames::fromStr(""), KeypointNames{});
    EXPECT_EQ(KeypointNames::fromStr("null"), KeypointNames{});
    EXPECT_EQ(KeypointNames::fromStr("[]"), empty);
    EXPECT_EQ(KeypointNames::fromStr("{}"), empty);
    EXPECT_EQ(KeypointNames::fromStr(R"(["nose","tail"])"), contiguous);
    EXPECT_EQ(KeypointNames::fromStr(R"({"2":"nose","10":"tail"})"), sparse);
    EXPECT_EQ(Meta::fromStr<KeypointNames>(R"(["nose","tail"])"), contiguous);
    EXPECT_EQ(Meta::fromStr<KeypointNames>(R"({"2":"nose","10":"tail"})"), sparse);
}

TEST_P(KeypointNamesRoundTripTest, ToStrFromStr) {
    const auto& names = GetParam();
    const auto text = names.toStr();

    if(names.names.has_value()) {
        ASSERT_FALSE(text.empty());
        EXPECT_EQ(text.front(), '{');
        EXPECT_EQ(text.back(), '}');
    } else {
        EXPECT_EQ(text, "null");
    }

    EXPECT_EQ(track::detect::KeypointNames::fromStr(text), names);
    EXPECT_EQ(track::detect::KeypointNames::fromStr(text.c_str()), names);
    EXPECT_EQ(track::detect::KeypointNames::fromStr(std::string_view(text)), names);
    EXPECT_EQ(Meta::fromStr<track::detect::KeypointNames>(Meta::toStr(names)), names);
    EXPECT_EQ(Meta::fromStr<track::detect::KeypointNames>(text.c_str()), names);
    EXPECT_EQ(Meta::fromStr<track::detect::KeypointNames>(std::string_view(text)), names);
}

TEST_P(KeypointNamesRoundTripTest, ToJsonFromStr) {
    const auto& names = GetParam();
    const auto json = cvt2json(names);

    if(names.names.has_value()) {
        ASSERT_TRUE(json.is_object());
        const auto& fields = json.get_object();
        EXPECT_EQ(fields.size(), names.names->size());
        for(const auto& [index, name] : *names.names) {
            const auto key = std::to_string(index);
            ASSERT_TRUE(fields.contains(key));
            ASSERT_TRUE(fields.at(key).is_string());
            EXPECT_EQ(fields.at(key).get_string(), name);
        }
    } else {
        EXPECT_TRUE(json.is_null());
    }

    const auto serialized = glz::write_json(json);
    ASSERT_TRUE(serialized.has_value());

    EXPECT_EQ(Meta::fromStr<track::detect::KeypointNames>(serialized.value()), names);
}

INSTANTIATE_TEST_SUITE_P(
    KeypointNames,
    KeypointNamesRoundTripTest,
    ::testing::Values(
        track::detect::KeypointNames{},
        track::detect::KeypointNames{.names = std::map<size_t, std::string>{}},
        track::detect::KeypointNames{.names = std::map<size_t, std::string>{{0,"nose"}, {1,"left_eye"}, {2,"right_eye"}}},
        track::detect::KeypointNames{.names = std::map<size_t, std::string>{{2,"nose"}, {10,"left_eye"}, {42,"tail"}}},
        track::detect::KeypointNames{.names = std::map<size_t, std::string>{
            {0,""}, {1,"left eye"}, {2,"tail,tip"}, {3,R"(quoted "name")"}, {4,R"(back\slash)"}
        }}
    ));

TEST(KeypointNamesTest, LegacyArrayInputWritesMap) {
    const std::vector<std::pair<std::string, track::detect::KeypointNames>> cases{
        {"[]", {.names = std::map<size_t, std::string>{}}},
        {R"(["nose","left eye","tail,tip"])",
         {.names = std::map<size_t, std::string>{{0,"nose"}, {1,"left eye"}, {2,"tail,tip"}}}}
    };

    for(const auto& [input, expected] : cases) {
        SCOPED_TRACE(input);
        const auto names = Meta::fromStr<track::detect::KeypointNames>(input);
        EXPECT_EQ(names, expected);
        EXPECT_EQ(Meta::fromStr<track::detect::KeypointNames>(input.c_str()), expected);
        EXPECT_EQ(Meta::fromStr<track::detect::KeypointNames>(std::string_view(input)), expected);
        EXPECT_EQ(names.toStr(), Meta::toStr(*expected.names));
        const auto json = names.to_json();
        ASSERT_TRUE(json.is_object());
        EXPECT_EQ(glz::write_json(json).value(),
                  glz::write_json(cvt2json(*expected.names)).value());
    }
}

TEST(ConversionTest, FileObjects) {
    //dyn::MainFile object;
    //std::string buffer = file::Path("/Users/tristan/trex/Application/src/commons/examples/test_gui.json").read_file();
    
    //glz::error_ctx error;
    //ASSERT_EQ(error = glz::read_json(object, buffer), glz::error_code::none) << glz::format_error(error, buffer);
    
    RecentItemFile object;
    std::string buffer = recent_items_test;//file::Path("/Users/tristan/trex/Application/beta/Debug/TRex.app/Contents/MacOS/../Resources/../Resources/.trex_recent_files").read_file();
    
    glz::error_ctx error;
    ASSERT_EQ(error = glz::read_json(object, buffer), glz::error_code::none) << glz::format_error(error, buffer);
}

TEST(ConversionTest, RealObjects) {
    /*glz::generic json{};
    std::string buffer = R"([18446744073709551615,"Hello World",{"pi":3.14}])";
    glz::read_json(json, buffer);
    ASSERT_EQ(json[1].get<std::string>(), "Hello World");*/
    
    dyn::Object object;
    std::string buffer = R"({
        "type":"vlayout",
        "pos":[10,123],
        "children":[
            { "type":"button", 
              "color":[255,255,255],
              "font": {
                "size":1,
                "align":"left"
              }
            }
        ]
    })";
    glz::error_ctx error;
    ASSERT_EQ(error = glz::read_json(object, buffer), glz::error_code::none) << glz::format_error(error, buffer);
    //ASSERT_EQ(test.at("array").number, 18446744073709551615llu);
    
    //ASSERT_EQ(json[0].get<int64_t>(), 5);
    //ASSERT_EQ(json[2]["pi"].get<double>(), 3.14);
    //ASSERT_EQ(test.number.toStr(), "5");
}

TEST(ConversionTest, Website) {
    /*glz::generic json{};
    std::string buffer = R"([18446744073709551615,"Hello World",{"pi":3.14}])";
    glz::read_json(json, buffer);
    ASSERT_EQ(json[1].get<std::string>(), "Hello World");*/
    
    std::map<std::string, StructTest> test;
    std::string buffer = R"({"array":{"number":18446744073709551615,"text":"Hello World"}})";
    glz::error_ctx error;
    ASSERT_EQ(error = glz::read_json(test, buffer), glz::error_code::none) << glz::format_error(error, buffer);
    ASSERT_EQ(test.at("array").number, 18446744073709551615llu);
    
    //ASSERT_EQ(json[0].get<int64_t>(), 5);
    //ASSERT_EQ(json[2]["pi"].get<double>(), 3.14);
    //ASSERT_EQ(test.number.toStr(), "5");
}

/*TEST(ConversionTest, Basic) {
    glz::generic tuple_test = { 5.5, 5.5 };
    
    std::string s{};
    double dbl = 3.14;
    glz::generic dblj = dbl;
    glz::write_json(dblj, s);
    
    uint64_t nr = 55;

    static_assert(glz::detail::num_t<uint64_t>);
    glz::generic j = nr;
    ASSERT_TRUE(j.is_number());
    ASSERT_TRUE(j.holds<uint64_t>());
    glz::write_json(j, s);

    EXPECT_EQ(s, R"(55)");
    
    glz::write_json(j, s);
    
    glz::generic json = 64u;
    glz::error_ctx error;
    EXPECT_NO_THROW(error = glz::read_json(json, s));
    EXPECT_EQ(error, glz::error_code::none) << glz::format_error(error, s);
    EXPECT_TRUE(json.is_number());
    EXPECT_EQ(json.get_uint(), 55);
}

template <typename T>
class NumberConversionTest : public ::testing::Test {
protected:
    void test_conversion(T value) {
        std::string s;
        glz::generic json = value;
        glz::write_json(json, s);

        std::string expected;
        if constexpr(std::is_floating_point_v<T>) {
            std::stringstream ss;
            ss << value;
            expected = ss.str();
        } else {
            expected = Meta::toStr(value);
        }

        EXPECT_EQ(s, expected);
        
        glz::generic json_read;
        auto error = glz::read_json(json_read, s);
        EXPECT_EQ(error, glz::error_code::none) << glz::format_error(error, s);
        EXPECT_EQ(json_read.get<T>(), value);
    }
};

typedef ::testing::Types< uint64_t, int64_t, double> NumberTypes;
TYPED_TEST_SUITE(NumberConversionTest, NumberTypes);

TYPED_TEST(NumberConversionTest, BasicConversion) {
    this->test_conversion(static_cast<TypeParam>(42));
    this->test_conversion(static_cast<TypeParam>(-42));
    this->test_conversion(static_cast<TypeParam>(0));
    this->test_conversion(static_cast<TypeParam>(std::numeric_limits<TypeParam>::max()));
    this->test_conversion(static_cast<TypeParam>(std::numeric_limits<TypeParam>::min()));
}

TEST(FloatDoubleConversionTest, PrecisionCheck) {
    std::string s;
    double dbl = 3.141592653589793;
    glz::generic dblj = dbl;
    glz::write_json(dblj, s);
    
    EXPECT_EQ(s, "3.141592653589793");

    glz::generic json;
    auto error = glz::read_json(json, s);
    EXPECT_EQ(error, glz::error_code::none) << glz::format_error(error, s);
    EXPECT_EQ(json.get_float(), 3.141592653589793);
}

TEST(FloatDoubleConversionTest, ScientificNotation) {
    std::string s;
    double dbl = 1.23e-10;
    glz::generic dblj = dbl;
    glz::write_json(dblj, s);
    
    EXPECT_EQ(s, "1.23E-10");

    glz::generic json;
    auto error = glz::read_json(json, s);
    EXPECT_EQ(error, glz::error_code::none) << glz::format_error(error, s);
    EXPECT_EQ(json.get_float(), 1.23e-10);
}

TEST(FloatDoubleConversionTest, ParsesScientificNotation) {
    EXPECT_FLOAT_EQ(Meta::fromStr<float>("1e-7"), 1e-7f);
    EXPECT_DOUBLE_EQ(Meta::fromStr<double>("1E-7"), 1e-7);
    EXPECT_FLOAT_EQ(Meta::fromStr<float>("2.5E+3"), 2500.f);
    EXPECT_DOUBLE_EQ(Meta::fromStr<double>("2.5e+3"), 2500.);
}

TEST(FloatDoubleConversionTest, RespectsViewBounds) {
    const std::string input = "1.25";
    EXPECT_DOUBLE_EQ(_Meta::fromStr<double>(std::string_view(input.data(), 3)), 1.2);
}

TEST(FloatDoubleConversionTest, RejectsTrailingCharacters) {
    EXPECT_THROW(Meta::fromStr<float>("1.25junk"), std::runtime_error);
    EXPECT_THROW(Meta::fromStr<double>("1.25junk"), std::runtime_error);
}

TEST(FloatDoubleConversionTest, ParsesLongDouble) {
    EXPECT_EQ(Meta::fromStr<long double>("1.25"), 1.25L);
}

TEST(IntegerConversionTest, LargeIntegers) {
    std::string s;
    uint64_t large_uint = 18446744073709551615ULL; // Max value for uint64_t
    glz::generic json_uint = large_uint;
    glz::write_json(json_uint, s);
    
    EXPECT_EQ(s, "18446744073709551615");

    glz::generic json;
    auto error = glz::read_json(json, s);
    EXPECT_EQ(error, glz::error_code::none) << glz::format_error(error, s);
    EXPECT_EQ(json.get<uint64_t>(), 18446744073709551615ULL);

    int64_t large_int = 9223372036854775807LL; // Max value for int64_t
    glz::generic json_int = large_int;
    glz::write_json(json_int, s);
    
    EXPECT_EQ(s, "9223372036854775807");

    glz::generic json_i;
    error = glz::read_json(json_i, s);
    EXPECT_EQ(error, glz::error_code::none) << glz::format_error(error, s);
    EXPECT_EQ(json_i.get<int64_t>(), 9223372036854775807LL);
}

TEST(ErrorHandlingTest, InvalidJson) {
    std::string invalid_json = R"({"invalid": )"; // malformed JSON
    glz::generic input;
    auto error = glz::read_json(input, invalid_json);
    EXPECT_NE(error, glz::error_code::none);
}

TEST(ErrorHandlingTest, NonNumberToNumber) {
    std::string invalid_json = R"("not a number")";
    glz::generic input;
    auto error = glz::read_json(input, invalid_json);
    EXPECT_NE(error, glz::error_code::none);
}

TEST(ErrorHandlingTest, ValidStringToNumber) {
    std::string valid_number = "123";
    glz::generic input;
    auto error = glz::read_json(input, valid_number);
    EXPECT_EQ(error, glz::error_code::none) << glz::format_error(error, valid_number);
    EXPECT_EQ(input.get<int64_t>(), 123);
}*/


TEST(CacheSizeTest, Basic) {
    UNUSED(lower);
    // Equivalence tests between std::optional and TrivialOptional
    {
        // Empty-state equivalence
        TrivialOptional<uint32_t> t_empty{};
        std::optional<uint32_t> o_empty{};
        EXPECT_FALSE(t_empty.has_value());
        EXPECT_FALSE(o_empty.has_value());

        // Value-state equivalence
        TrivialOptional<uint32_t> t_val{42u};
        std::optional<uint32_t> o_val{42u};
        EXPECT_TRUE(t_val.has_value());
        EXPECT_TRUE(o_val.has_value());
        EXPECT_EQ(t_val.value(), o_val.value());
        
        // Test default constructor
        TrivialOptional<uint32_t> bla{};
        if(bla.has_value()) {
            EXPECT_EQ(bla.value(), uint32_t(-1));
        }
        EXPECT_FALSE(bla.has_value());
        
        TrivialOptional<uint32_t> blub{42};
        EXPECT_TRUE(blub.has_value());
        EXPECT_EQ(blub.value(), 42u);
        
        blub = bla;
        if(blub.has_value()) {
            EXPECT_EQ(blub.value(), uint32_t(-1));
        }
        EXPECT_FALSE(blub.has_value());

        TrivialOptional<uint32_t> boomage{42};
        boomage = {};
        if(boomage.has_value()) {
            EXPECT_EQ(boomage.value(), uint32_t(-1));
        }
        EXPECT_FALSE(boomage.has_value());
        
        boomage = 42u;
        EXPECT_TRUE(boomage.has_value());
        EXPECT_EQ(boomage.value(), 42u);
        
        // Reset/clear equivalence
        t_val = {};
        o_val.reset();
        EXPECT_FALSE(t_val.has_value());
        EXPECT_FALSE(o_val.has_value());
    }
    
    using namespace track;
    static_assert(TrivialOptional<uint32_t>::InvalidType == TrivialIllegalValueType::NegativeOne);
    static_assert(TrivialOptional<int32_t>::InvalidType == TrivialIllegalValueType::Lowest);
    static_assert(TrivialOptional<double>::InvalidType == TrivialIllegalValueType::Infinity);
    static_assert(TrivialOptional<uint32_t>::InvalidValue == uint32_t(-1));
    static_assert(TrivialOptional<int32_t>::InvalidValue == std::numeric_limits<int32_t>::lowest());
    static_assert(TrivialOptional<double>::InvalidValue == std::numeric_limits<double>::infinity());
    static_assert(std::is_trivially_copyable_v<TrivialOptional<uint32_t>>);
    static_assert(std::is_trivially_copyable_v<TrivialOptional<int32_t>>);
    static_assert(std::is_trivially_copyable_v<TrivialOptional<double>>);
    Print("cache(",sizeof(IndividualCache), ") float(", sizeof(float), ") vec2(", sizeof(Vec2), ") frame_t(", sizeof(Frame_t), ") ", " trivial(", sizeof(TrivialOptional<uint32_t>), ") vs. optional(", sizeof(std::optional<uint32_t>),")");
    //static_assert(std::is_trivial_v<Frame_t>);
    
    
}

TEST(JSONTest, TestBasicJSON) {
    std::vector<std::pair<std::string, std::vector<std::string>>> object {
        {{"X", {"RAW", "WCENTROID"}}}
    };
    SETTING(graphs) = object;
    
    auto json = SETTING(graphs).to_json();
    ASSERT_EQ(Meta::fromStr<std::string>(glz::write_json(json).value()), SETTING(graphs).valueString());
}

TEST(JSONTest, TestSkeletonJSON) {
    blob::Pose::Skeletons object{
        ._skeletons = {{"skeleton",
            blob::Pose::Skeleton{{
                {0, 1, "first"},
                {1, 2, "second"}
            }}
        }}
    };
    SETTING(skeleton) = object;
    
    auto json = SETTING(skeleton).to_json();
    ASSERT_EQ(Meta::fromStr<std::string>(glz::write_json(json).value()), SETTING(skeleton).valueString());
}

TEST(ShapeListTest, ParsesDocumentedExample) {
    const auto shapes = Meta::fromStr<track::ShapeList>(
        "[[[100,100],[200,100],[200,200],[100,200]],[[300,100],[400,100],[350,200]]]");
    const std::vector<std::vector<Vec2>> actual(shapes.begin(), shapes.end());
    const std::vector<std::vector<Vec2>> expected{
        {Vec2(100,100), Vec2(200,100), Vec2(200,200), Vec2(100,200)},
        {Vec2(300,100), Vec2(400,100), Vec2(350,200)}
    };

    ASSERT_EQ(actual.size(), expected.size());
    for(size_t i = 0; i < expected.size(); ++i) {
        EXPECT_TRUE(std::is_permutation(actual[i].begin(), actual[i].end(),
                                       expected[i].begin(), expected[i].end()));
    }
}

TEST(JSONTest, TestVec2JSON) {
    std::vector<Vec2> object {
        Vec2(10,25)
    };
    SETTING(vectors) = object;
    SETTING(number) = 5;
    SETTING(big_number) = uint64_t(std::numeric_limits<uint64_t>::max());
    
    /// the strings will not be exactly the same.
    auto json = SETTING(vectors).to_json();
    ASSERT_EQ(Meta::fromStr<std::vector<Vec2>>(Meta::fromStr<std::string>(glz::write_json(json).value())), object);
    
    /// check whether it removes trailing zeros
    auto s = glz::write_json(json).value();
    ASSERT_STREQ(s.c_str(), "[[10,25]]");
    
    json = SETTING(number).to_json();
    s = glz::write_json(json).value();
    ASSERT_STREQ(s.c_str(), "5");
    
    json = SETTING(big_number).to_json();
    s = glz::write_json(json).value();
    /// currently not achievable - only in custom structs
    //ASSERT_EQ(s, SETTING(big_number).get().valueString());
}

// Tests for the split function.
TEST(SplitTest, TestBasicSplit) {
    std::string s = "foo,bar,baz";
    std::vector<std::string_view> expected = {"foo", "bar", "baz"};
    auto result = split(s, ',');
    static_assert(are_the_same<decltype(result), decltype(expected)>, "Has to be a vector of string_view");
    EXPECT_EQ(result, expected);
    
    for(auto &view : result) {
        EXPECT_GE(view.data(), s.data());
        EXPECT_LE(view.data() + view.length(), s.data() + s.length());
    }

    std::wstring ws = L"hello,world";
    std::vector<std::wstring_view> expected_ws = {L"hello", L"world"};
    EXPECT_EQ(split(ws, ','), expected_ws);
}

TEST(SplitTest, SplitsStringViewWithinItsBounds) {
    const std::string buffer = "[first,second]";
    const auto input = std::string_view(buffer).substr(1, buffer.size() - 2);

    const auto parts = split(input, ',');

    const std::vector<std::string_view> expected{"first", "second"};
    ASSERT_EQ(parts, expected);
    EXPECT_EQ(parts[0].data(), input.data());
    EXPECT_EQ(parts[1].data(), input.data() + input.find("second"));
}

TEST(SplitTest, CombinedTests) {
    // Test data
    std::vector<std::tuple<std::string, char, bool, bool, std::vector<std::string>>> test_data{
        {"a,b,c,d,e", ',', false, false, {"a", "b", "c", "d", "e"}},
        {"a,,b,c,d,,e,", ',', true, false, {"a", "b", "c", "d", "e"}},
        {" a , b , c , d , e ", ',', false, true, {"a", "b", "c", "d", "e"}},
        {" a ,, b , c , d ,, e ,", ',', true, true, {"a", "b", "c", "d", "e"}},
        {"", ',', false, false, {""}},
        {"abcdef", ',', false, false, {"abcdef"}}
    };

    // Test for normal string
    for (const auto& [input, separator, skip_empty, trim, expected] : test_data) {
        EXPECT_EQ(split(input, separator, skip_empty, trim), expected);
    }

    // Test data for wide string
    std::vector<std::tuple<std::wstring, char, bool, bool, std::vector<std::wstring>>> test_data_wide{
        {L"a,b,c,d,e", ',', false, false, {L"a", L"b", L"c", L"d", L"e"}},
        {L"a,,b,c,d,,e,", ',', true, false, {L"a", L"b", L"c", L"d", L"e"}},
        {L" a , b , c , d , e ", ',', false, true, {L"a", L"b", L"c", L"d", L"e"}},
        {L" a ,, b , c , d ,, e ,", ',', true, true, {L"a", L"b", L"c", L"d", L"e"}},
        {L"", ',', false, false, {L""}},
        {L"abcdef", ',', false, false, {L"abcdef"}}
    };

    // Test for wide string
    for (const auto& [input, separator, skip_empty, trim, expected] : test_data_wide) {
        EXPECT_EQ(split(input, separator, skip_empty, trim), expected);
    }
}

TEST(SplitTest, ComplexTests) {
    // Test data
    std::vector<std::tuple<std::string, char, bool, bool, std::vector<std::string>>> test_data{
        // Test case with multiple characters between separators and mixed casing
        {"HeLLo:WorlD:::AnoTher:Word", ':', true, false, {"HeLLo", "WorlD", "AnoTher", "Word"}},

        // Test case with spaces and tabs around separators, and trimming enabled
        {" apple , banana  , cherry, kiwi , peach ", ',', false, true, {"apple", "banana", "cherry", "kiwi", "peach"}},

        // Test case with different consecutive separators, and skip_empty enabled
        {"this||is|||a||test|||", '|', true, false, {"this", "is", "a", "test"}},

        // Test case with varying spaces between words and trimming enabled
        {"first    second   third       fourth", ' ', true, true, {"first", "second", "third", "fourth"}},
    };

    // Test for normal string
    for (const auto& [input, separator, skip_empty, trim, expected] : test_data) {
        EXPECT_EQ(split(input, separator, skip_empty, trim), expected);
    }

    // Test data for wide string
    std::vector<std::tuple<std::wstring, char, bool, bool, std::vector<std::wstring>>> test_data_wide{
        // Test case with multiple characters between separators and mixed casing (wide string)
        {L"HeLLo:WorlD:::AnoTher:Word", ':', true, false, {L"HeLLo", L"WorlD", L"AnoTher", L"Word"}},

        // Test case with spaces and tabs around separators, and trimming enabled (wide string)
        {L" apple , banana     , cherry, kiwi , peach ", ',', false, true, {L"apple", L"banana", L"cherry", L"kiwi", L"peach"}},

        // Test case with different consecutive separators, and skip_empty enabled (wide string)
        {L"this||is|||a||test|||", '|', true, false, {L"this", L"is", L"a", L"test"}},

        // Test case with varying spaces between words and trimming enabled (wide string)
        {L"first   second      third    fourth", ' ', true, true, {L"first", L"second", L"third", L"fourth"}},
        
        // Test case with varying spaces between words and trimming disabled (wide string)
        {L"first   second      third    fourth", ' ', true, true, {L"first", L"second", L"third", L"fourth"}},
    };

    // Test for wide string
    for (const auto& [input, separator, skip_empty, trim, expected] : test_data_wide) {
        EXPECT_EQ(split(input, separator, skip_empty, trim), expected);
    }
}



TEST(SplitTest, TestEmptyString) {
    std::string s = "";
    std::vector<std::string_view> expected = {""};
    EXPECT_EQ(split(s, ','), expected);

    std::wstring ws = L"";
    std::vector<std::wstring_view> expected_ws = {L""};
    EXPECT_EQ(split(ws, ','), expected_ws);
}

TEST(SplitTest, TestSingleDelimiter) {
    std::string s = ",";
    std::vector<std::string_view> expected = {"", ""};
    EXPECT_EQ(split(s, ',', false, false), expected);

    std::wstring ws = L",";
    std::vector<std::wstring_view> expected_ws = {L"", L""};
    EXPECT_EQ(split(ws, ',', false, false), expected_ws);
}

TEST(SplitTest, TestNoDelimiter) {
    std::string s = "foobar";
    std::vector<std::string_view> expected = {"foobar"};
    EXPECT_EQ(split(s, ','), expected);

    std::wstring ws = L"hello";
    std::vector<std::wstring_view> expected_ws = {L"hello"};
    EXPECT_EQ(split(ws, ','), expected_ws);
}

TEST(SplitTest, TestMultipleDelimiters) {
    std::string s = "foo,,bar,,baz";
    std::vector<std::string_view> expected = {"foo", "", "bar", "", "baz"};
    auto result = split(s, ',');
    EXPECT_EQ(result, expected);
    
    for(auto &view : result) {
        EXPECT_GE(view.data(), s.data());
        EXPECT_LE(view.data() + view.length(), s.data() + s.length());
    }

    std::wstring ws = L"hello, ,world";
    std::vector<std::wstring_view> expected_ws = {L"hello", L" ", L"world"};
    EXPECT_EQ(split(ws, ','), expected_ws);
}

TEST(SplitTest, TestTrimming) {
    std::string s = "  foo , bar ,  baz  ";
    std::vector<std::string_view> expected = {"foo", "bar", "baz"};
    EXPECT_EQ(split(s, ',', false, true), expected);

    std::wstring ws = L"  hello  ,  world  ";
    std::vector<std::wstring_view> expected_ws = {L"hello", L"world"};
    EXPECT_EQ(split(ws, ',', false, true), expected_ws);
}

TEST(StringTrimTests, LTrimBasicTest) {
    std::string str1 = "    leading";
    auto result1 = ltrim(str1);
    ASSERT_EQ(result1, "leading");

    std::string_view str2 = "    leading";
    auto result2 = ltrim(str2);
    ASSERT_EQ(result2, "leading");
}

TEST(StringTrimTests, LTrimNoTrimTest) {
    std::string str1 = "noleading";
    auto result1 = ltrim(str1);
    ASSERT_EQ(result1, "noleading");

    std::string_view str2 = "noleading";
    auto result2 = ltrim(str2);
    ASSERT_EQ(result2, "noleading");
}

TEST(StringTrimTests, RTrimBasicTest) {
    std::string str1 = "trailing    ";
    auto result1 = rtrim(str1);
    ASSERT_EQ(result1, "trailing");

    std::string_view str2 = "trailing    ";
    auto result2 = rtrim(str2);
    ASSERT_EQ(result2, "trailing");
}

TEST(StringTrimTests, RTrimNoTrimTest) {
    std::string str1 = "notrailing";
    auto result1 = rtrim(str1);
    ASSERT_EQ(result1, "notrailing");

    std::string_view str2 = "notrailing";
    auto result2 = rtrim(str2);
    ASSERT_EQ(result2, "notrailing");
}

TEST(StringTrimTests, LTrimConstRefTest) {
    const std::string str = "    leading";
    auto result = ltrim(str);
    ASSERT_EQ(result, "leading");
}

TEST(StringTrimTests, RTrimConstRefTest) {
    const std::string str = "trailing    ";
    auto result = rtrim(str);
    ASSERT_EQ(result, "trailing");
}

TEST(StringTrimTests, LTrimRValueTest) {
    auto result = ltrim(std::string("    leading"));
    ASSERT_EQ(result, "leading");
}

TEST(StringTrimTests, RTrimRValueTest) {
    auto result = rtrim(std::string("trailing    "));
    ASSERT_EQ(result, "trailing");
}

TEST(StringTrimTests, LTrimEmptyTest) {
    std::string str = "";
    auto result = ltrim(str);
    ASSERT_EQ(result, "");

    std::string_view str2 = "";
    auto result2 = ltrim(str2);
    ASSERT_EQ(result2, "");
}

TEST(StringTrimTests, RTrimEmptyTest) {
    std::string str = "";
    auto result = rtrim(str);
    ASSERT_EQ(result, "");

    std::string_view str2 = "";
    auto result2 = rtrim(str2);
    ASSERT_EQ(result2, "");
}

TEST(StringTrimTests, TrimOnlySpacesTest) {
    std::string str1 = "    ";
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "");

    std::string_view str2 = "    ";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "");
}

TEST(StringTrimTests, TrimMixedSpacesTest) {
    std::string str1 = " \t \r \n ";
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "");

    std::string_view str2 = " \t \r \n ";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "");
}

TEST(StringTrimTests, TrimConstRefTest) {
    const std::string str = "  both  ";
    auto result = trim(str);
    ASSERT_EQ(result, "both");
}

TEST(StringTrimTests, TrimRValueTest) {
    auto result = trim(std::string("  both  "));
    ASSERT_EQ(result, "both");
}

TEST(StringTrimTests, TrimEmptyTest) {
    std::string str1 = "";
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "");

    std::string_view str2 = "";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "");
}

TEST(SplitTest, TestSkipEmpty) {
    std::string s = "foo,,bar,,baz";
    std::vector<std::string_view> expected = {"foo", "bar", "baz"};
    EXPECT_EQ(split(s, ',', true, false), expected);

    std::wstring ws = L"hello, ,world";
    std::vector<std::wstring_view> expected_ws = {L"hello", L" ", L"world"};
    EXPECT_EQ(split(ws, ',', false, false), expected_ws);
}

TEST(StringTrimTests, LTrimUTF8Test) {
    // Test with leading Unicode whitespace characters (e.g., U+3000 IDEOGRAPHIC SPACE)
    std::string str1 = "　　leading"; // Each '　' is U+3000
    auto result1 = ltrim(str1);
    ASSERT_EQ(result1, "leading");

    std::string_view str2 = "　　leading";
    auto result2 = ltrim(str2);
    ASSERT_EQ(result2, "leading");

    // Test with mixed ASCII and Unicode whitespace
    std::string str3 = " \t\n　leading";
    auto result3 = ltrim(str3);
    ASSERT_EQ(result3, "leading");

    std::string_view str4 = " \t\n　leading";
    auto result4 = ltrim(str4);
    ASSERT_EQ(result4, "leading");
}

TEST(StringTrimTests, RTrimUTF8Test) {
    // Test with trailing Unicode whitespace characters
    std::string str1 = "trailing　　";
    auto result1 = rtrim(str1);
    ASSERT_EQ(result1, "trailing");

    std::string_view str2 = "trailing　　";
    auto result2 = rtrim(str2);
    ASSERT_EQ(result2, "trailing");

    // Test with mixed ASCII and Unicode whitespace
    std::string str3 = "trailing \t\n　";
    auto result3 = rtrim(str3);
    ASSERT_EQ(result3, "trailing");

    std::string_view str4 = "trailing \t\n　";
    auto result4 = rtrim(str4);
    ASSERT_EQ(result4, "trailing");
}

TEST(StringTrimTests, TrimUTF8Test) {
    // Test with leading and trailing Unicode whitespace characters
    std::string str1 = "　　both　　";
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "both");

    std::string_view str2 = "　　both　　";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "both");

    // Test with mixed ASCII and Unicode whitespace
    std::string str3 = "\t \n　both　 \n\t";
    auto result3 = trim(str3);
    ASSERT_EQ(result3, "both");

    std::string_view str4 = "\t \n　both　 \n\t";
    auto result4 = trim(str4);
    ASSERT_EQ(result4, "both");
}

TEST(StringTrimTests, TrimUTF8NonWhitespaceTest) {
    // Test strings with non-whitespace multibyte UTF-8 characters to ensure they are not trimmed
    std::string str1 = "Привет"; // "Hello" in Russian
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "Привет");

    std::string_view str2 = "こんにちは"; // "Hello" in Japanese
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "こんにちは");
}

TEST(StringTrimTests, TrimUTF8ComplexWhitespaceTest) {
    // Test with various Unicode whitespace characters
    std::string unicode_whitespace = "           "; // U+2000 to U+200A spaces
    std::string str1 = unicode_whitespace + "text" + unicode_whitespace;
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "text");

    std::string str2 = unicode_whitespace + "text" + unicode_whitespace;
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "text");
}

TEST(StringTrimTests, TrimEmptyUTF8Test) {
    // Test with a string that contains only Unicode whitespace
    std::string str1 = "　　"; // Only IDEOGRAPHIC SPACE (U+3000)
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "");

    std::string_view str2 = "  "; // EN QUAD (U+2000) and EM QUAD (U+2001)
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "");
}

TEST(StringTrimTests, TrimMixedWhitespaceTest) {
    // Use UTF-8 byte sequences for ZERO WIDTH SPACE and WORD JOINER
    std::string str1 = "\xE2\x80\x8B\xE2\x81\xA0text\xE2\x80\x8B\xE2\x81\xA0";
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "text");

    std::string_view str2 = "\xE2\x80\x8B\xE2\x81\xA0text\xE2\x80\x8B\xE2\x81\xA0";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "text");
}

TEST(StringTrimTests, TrimNoWhitespaceTest) {
    // Test with a string that has no whitespace
    std::string str1 = "nowhitespace";
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "nowhitespace");

    std::string_view str2 = "nowhitespace";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "nowhitespace");
}

TEST(StringTrimTests, TrimFullWidthSpacesTest) {
    // Test with full-width spaces (commonly used in CJK languages)
    std::string str1 = "　　fullwidth spaces　　";
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "fullwidth spaces");

    std::string_view str2 = "　　fullwidth spaces　　";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "fullwidth spaces");
}

TEST(StringTrimTests, TrimCombiningCharactersTest) {
    // Test with combining characters to ensure they are not trimmed
    std::string str1 = "e\xcc\x81" "e\xcc\x80" "e\xcc\x82"; // e with acute, grave, and circumflex accents
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "e\xcc\x81" "e\xcc\x80" "e\xcc\x82");

    std::string_view str2 = "e\xcc\x81" "e\xcc\x80" "e\xcc\x82";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "e\xcc\x81" "e\xcc\x80" "e\xcc\x82");
}

TEST(StringTrimTests, TrimEmojiTest) {
    // Test with emoji characters to ensure they are not trimmed
    std::string str1 = "😀😃😄";
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "😀😃😄");

    std::string_view str2 = "😀😃😄";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "😀😃😄");
}

TEST(StringTrimTests, TrimStringWithNonBreakingSpace) {
    // Use UTF-8 byte sequences for NO-BREAK SPACE
    std::string str1 = "\xC2\xA0\xC2\xA0non-breaking\xC2\xA0\xC2\xA0";
    auto result1 = trim(str1);
    ASSERT_EQ(result1, "non-breaking");

    std::string_view str2 = "\xC2\xA0\xC2\xA0non-breaking\xC2\xA0\xC2\xA0";
    auto result2 = trim(str2);
    ASSERT_EQ(result2, "non-breaking");
}

// repeat

TEST(RepeatTest, TestBasicRepeat) {
  std::string s = "hello";
  std::string expected = "hellohellohellohellohello";
  EXPECT_EQ(repeat(s, 5), expected);
}

TEST(RepeatTest, TestEmptyString) {
  std::string s = "";
  std::string expected = "";
  EXPECT_EQ(repeat(s, 10), expected);
}

TEST(RepeatTest, TestZeroRepetitions) {
  std::string s = "world";
  std::string expected = "";
  EXPECT_EQ(repeat(s, 0), expected);
}

TEST(RepeatTest, TestLargeRepetitions) {
  std::string s = "abc";
  std::string expected = "";
  for (int i = 0; i < 1000000; i++) {
    expected += s;
  }
  EXPECT_EQ(repeat(s, 1000000), expected);
}

// upper lower
// Test with identical strings
TEST(StringLowercaseEqual, IdenticalStrings) {
    std::string_view str1 = "hello";
    const char str2[] = "hello";
    EXPECT_TRUE(utils::lowercase_equal_to(str1, str2));
}

// Test with different strings
TEST(StringLowercaseEqual, DifferentStrings) {
    std::string_view str1 = "hello";
    const char str2[] = "world";
    EXPECT_FALSE(utils::lowercase_equal_to(str1, str2));
}

// Test with strings that differ only in case
TEST(StringLowercaseEqual, CaseInsensitive) {
    std::string_view str1 = "Hello";
    const char str2[] = "hello";
    EXPECT_TRUE(utils::lowercase_equal_to(str1, str2));
}

// Test with one string as a substring of the other
TEST(StringLowercaseEqual, Substring) {
    std::string_view str1 = "hello";
    const char str2[] = "hell";
    EXPECT_FALSE(utils::lowercase_equal_to(str1, str2));
}

// Test with empty strings
TEST(StringLowercaseEqual, EmptyStrings) {
    std::string_view str1 = "";
    const char str2[] = "";
    EXPECT_TRUE(utils::lowercase_equal_to(str1, str2));
}

// Test with empty strings
TEST(StringLowercaseEqual, RawTest) {
    std::string_view str1 = "RAW";
    EXPECT_TRUE(utils::lowercase_equal_to(str1, "raw"));
}

// Test with non-alphabetic characters
TEST(StringLowercaseEqual, NonAlphabetic) {
    std::string_view str1 = "123@!";
    const char str2[] = "123@!";
    EXPECT_TRUE(utils::lowercase_equal_to(str1, str2));
}

// Test with strings containing uppercase non-alphabetic characters
TEST(StringLowercaseEqual, MixedCaseNonAlphabetic) {
    std::string_view str1 = "HeLlO123@!";
    const char str2[] = "hello123@!";
    EXPECT_TRUE(utils::lowercase_equal_to(str1, str2));
}

TEST(StringUtilTest, Lowercase) {
    // Test with std::string
    EXPECT_EQ(lowercase(std::string("Hello")), "hello");
    
    // Test with std::wstring
    EXPECT_EQ(lowercase(std::wstring(L"Hello")), L"hello");
    
    // Test with std::string_view
    EXPECT_EQ(lowercase(std::string_view("Hello")), "hello");
    
    // Test with const char*
    EXPECT_EQ(lowercase("Hello"), "hello");
    
    // Test with const wchar_t*
    EXPECT_EQ(lowercase(L"Hello"), L"hello");

    // Test with an empty std::string
    EXPECT_EQ(lowercase(std::string("")), "");

    // Test with an empty std::string_view
    EXPECT_EQ(lowercase(std::string_view("")), "");
}

TEST(StringUtilTest, Uppercase) {
    // Test with std::string
    EXPECT_EQ(uppercase(std::string("Hello")), "HELLO");
    
    // Test with std::wstring
    EXPECT_EQ(uppercase(std::wstring(L"Hello")), L"HELLO");
    
    // Test with std::string_view
    EXPECT_EQ(uppercase(std::string_view("Hello")), "HELLO");
    
    // Test with const char*
    EXPECT_EQ(uppercase("Hello"), "HELLO");
    
    // Test with const wchar_t*
    EXPECT_EQ(uppercase(L"Hello"), L"HELLO");

    // Test with an empty std::string
    EXPECT_EQ(uppercase(std::string("")), "");

    // Test with an empty std::string_view
    EXPECT_EQ(uppercase(std::string_view("")), "");
}

// find_replace

TEST(FindReplaceTest, BasicTest) {
    std::string str = "The quick brown fox jumps over the lazy dog.";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {
        {"quick", "fast"},
        {"brown", "red"},
        {"jumps", "leaps"},
        {"lazy", "sleepy"}
    };
    std::string expected = "The fast red fox leaps over the sleepy dog.";
    EXPECT_EQ(find_replace(str, search_strings), expected);
}

TEST(FindReplaceTest, EmptyInput) {
    std::string str = "";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {
        {"quick", "fast"},
        {"brown", "red"},
        {"jumps", "leaps"},
        {"lazy", "sleepy"}
    };
    std::string expected = "";
    EXPECT_EQ(find_replace(str, search_strings), expected);
}

TEST(FindReplaceTest, NoMatches) {
    std::string str = "The quick brown fox jumps over the lazy dog.";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {
        {"foo", "bar"},
        {"baz", "qux"}
    };
    std::string expected = "The quick brown fox jumps over the lazy dog.";
    EXPECT_EQ(find_replace(str, search_strings), expected);
}

TEST(FindReplaceTest, OverlappingMatches) {
    std::string str = "The quick brown fox jumps over the lazy dog.";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {
        {"the", "THE"},
        {"THE", "the"},
    };
    std::string expected = "The quick brown fox jumps over THE lazy dog.";
    EXPECT_EQ(find_replace(str, search_strings), expected);
}



TEST(FindReplaceTest, EmptyInputString) {
    std::string input = "";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"abc", "xyz"}, {"def", "uvw"}};
    std::string result = find_replace(input, search_strings);
    ASSERT_EQ(result, "");
}


TEST(FindReplaceTest, EmptySearchStrings) {
    std::string str = "The quick brown fox jumps over the lazy dog.";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {};
    std::string expected = "The quick brown fox jumps over the lazy dog.";
    EXPECT_EQ(find_replace(str, search_strings), expected);
    
    {
        std::string input = "abcdefgh";
        std::vector<std::pair<std::string_view, std::string_view>> search_strings;
        std::string result = find_replace(input, search_strings);
        ASSERT_EQ(result, "abcdefgh");
    }
}

TEST(FindReplaceTest, EmptyInputAndSearchStrings) {
    std::string input = "";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings;
    std::string result = find_replace(input, search_strings);
    ASSERT_EQ(result, "");
}

TEST(FindReplaceTest, NoMatchingSearchStrings) {
    std::string input = "abcdefgh";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"ijk", "xyz"}, {"lmn", "uvw"}};
    std::string result = find_replace(input, search_strings);
    ASSERT_EQ(result, "abcdefgh");
}

TEST(FindReplaceTest, SomeMatchingSearchStrings) {
    std::string input = "abcdefgh";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"abc", "xyz"}, {"lmn", "uvw"}};
    std::string result = find_replace(input, search_strings);
    ASSERT_EQ(result, "xyzdefgh");
}

TEST(FindReplaceTest, AllMatchingSearchStrings) {
    std::string input = "abcdefgh";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"abc", "xyz"}, {"def", "uvw"}};
    std::string result = find_replace(input, search_strings);
    ASSERT_EQ(result, "xyzuvwgh");
}

TEST(FindReplaceTest, MultipleInstancesOfSearchStrings) {
    std::string input = "abcdeabc";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"abc", "xyz"}};
    std::string result = find_replace(input, search_strings);
    ASSERT_EQ(result, "xyzdexyz");
}

TEST(FindReplaceTest, SpecialCharactersAndDigits) {
    std::string input = "a$b%c123";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"$", "X"}, {"%", "Y"}, {"1", "2"}};
    std::string result = find_replace(input, search_strings);
    ASSERT_EQ(result, "aXbYc223");
}

TEST(FindReplaceTest, IdenticalReplacements) {
    std::string input = "abcabc";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"abc", "abc"}};
    std::string result = find_replace(input, search_strings);
    ASSERT_EQ(result, "abcabc");
}

TEST(FindReplaceTest, ComplexSearchStrings) {
    std::string input = "A quick brown fox jumps over the lazy dog, and the dog returns the favor.";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {
        {"quick", "swift"},
        {"the lazy dog", "a sleeping canine"},
        {"the favor", "a compliment"}
    };
    std::string expected = "A swift brown fox jumps over a sleeping canine, and the dog returns a compliment.";
    EXPECT_EQ(find_replace(input, search_strings), expected);
}

TEST(FindReplaceTest, UnicodeCharacters) {
    std::string input = "こんにちは世界";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"こんにちは", "さようなら"}, {"世界", "宇宙"}};
    std::string expected = "さようなら宇宙";
    EXPECT_EQ(find_replace(input, search_strings), expected);
}

TEST(FindReplaceTest, CaseSensitivity) {
    std::string input = "The Quick Brown Fox Jumps Over The Lazy Dog.";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"The", "A"}, {"Quick", "Swift"}, {"Brown", "Red"}};
    std::string expected = "A Swift Red Fox Jumps Over A Lazy Dog.";
    EXPECT_EQ(find_replace(input, search_strings), expected);
}

TEST(FindReplaceTest, ComplexOverlappingSearchStrings) {
    std::string input = "appleappletreeapple";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {{"apple", "orange"}, {"appletree", "peachtree"}};
    std::string expected = "orangeorangetreeorange";
    EXPECT_EQ(find_replace(input, search_strings), expected);
}

TEST(FindReplaceTest, RespectOrderOfSearchStrings) {
    std::string input = "this is an orangetree";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {
        {"orange", "apple"},
        {"orangetree", "appletree"},
    };
    std::string expected = "this is an appletree";
    EXPECT_EQ(find_replace(input, search_strings), expected);
}

TEST(FindReplaceTest, MultipleReplacementsInARow) {
    std::string input = "helloorangeapplegrape";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {
        {"orange", "banana"},
        {"apple", "cherry"},
        {"grape", "kiwi"},
    };
    std::string expected = "hellobananacherrykiwi";
    EXPECT_EQ(find_replace(input, search_strings), expected);
}

TEST(FindReplaceTest, OverlappingSearchStrings) {
    std::string input = "abcde";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {
        {"abc", "xyz"},
        {"bcd", "uv"},
    };
    std::string expected = "xyzde";
    EXPECT_EQ(find_replace(input, search_strings), expected);
}

TEST(FindReplaceTest, ReplaceSubstringsWithDifferentLengths) {
    std::string input = "this is an orangetree";
    std::vector<std::pair<std::string_view, std::string_view>> search_strings = {
        {"orange", "app"},
        {"orangetree", "appletree"},
    };
    std::string expected = "this is an apptree";
    EXPECT_EQ(find_replace(input, search_strings), expected);
}

// find_replace with single char pair

TEST(FindReplaceCharTest, BasicTest) {
    std::string input = "banana";
    std::pair<char, char> search_replace = {'a', 'o'};
    EXPECT_EQ(find_replace(input, search_replace), "bonono");
}

TEST(FindReplaceCharTest, EmptyInput) {
    std::string input = "";
    std::pair<char, char> search_replace = {'a', 'o'};
    EXPECT_EQ(find_replace(input, search_replace), "");
}

TEST(FindReplaceCharTest, NoMatches) {
    std::string input = "banana";
    std::pair<char, char> search_replace = {'x', 'y'};
    EXPECT_EQ(find_replace(input, search_replace), "banana");
}

TEST(FindReplaceCharTest, IdenticalReplacement) {
    std::string input = "banana";
    std::pair<char, char> search_replace = {'a', 'a'};
    EXPECT_EQ(find_replace(input, search_replace), "banana");
}

TEST(FindReplaceCharTest, AllCharactersMatch) {
    std::string input = "aaaa";
    std::pair<char, char> search_replace = {'a', 'b'};
    EXPECT_EQ(find_replace(input, search_replace), "bbbb");
}

TEST(FindReplaceCharTest, SpecialCharacters) {
    std::string input = "path/to/file";
    std::pair<char, char> search_replace = {'/', '\\'};
    EXPECT_EQ(find_replace(input, search_replace), "path\\to\\file");
}

TEST(FindReplaceCharTest, StringViewInput) {
    std::string_view input = "banana";
    std::pair<char, char> search_replace = {'n', 'm'};
    EXPECT_EQ(find_replace(input, search_replace), "bamama");
}

TEST(FindReplaceCharTest, MultipleInstancesOfSearchChar) {
    std::string input = "abcdeabc";
    std::pair<char, char> search_replace = {'a', 'x'};
    EXPECT_EQ(find_replace(input, search_replace), "xbcdexbc");
}

TEST(FindReplaceCharTest, CaseSensitivity) {
    std::string input = "AbaB";
    std::pair<char, char> search_replace = {'a', 'x'};
    EXPECT_EQ(find_replace(input, search_replace), "AbxB");
}

TEST(FindReplaceCharTest, UnicodeCharacters) {
    // multibyte utf-8 sequences must pass through untouched when
    // replacing a plain ascii char
    std::string input = "こんにちは 世界";
    std::pair<char, char> search_replace = {' ', '_'};
    EXPECT_EQ(find_replace(input, search_replace), "こんにちは_世界");
}

// find_replace with multiple char pairs

TEST(FindReplaceCharPairsTest, BasicTest) {
    std::string input = "banana";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'b', 'c'},
        {'a', 'o'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "conono");
}

TEST(FindReplaceCharPairsTest, EmptyInput) {
    std::string input = "";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'a', 'o'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "");
}

TEST(FindReplaceCharPairsTest, EmptyPairs) {
    std::string input = "banana";
    std::vector<std::pair<char, char>> search_replace_pairs;
    EXPECT_EQ(find_replace(input, search_replace_pairs), "banana");
}

TEST(FindReplaceCharPairsTest, EmptyInputAndPairs) {
    std::string input = "";
    std::vector<std::pair<char, char>> search_replace_pairs;
    EXPECT_EQ(find_replace(input, search_replace_pairs), "");
}

TEST(FindReplaceCharPairsTest, NoMatches) {
    std::string input = "banana";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'x', 'y'},
        {'z', 'w'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "banana");
}

TEST(FindReplaceCharPairsTest, FirstMatchingPairWins) {
    std::string input = "banana";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'a', 'x'},
        {'a', 'y'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "bxnxnx");
}

TEST(FindReplaceCharPairsTest, ReplacementsDoNotCascade) {
    // once a char is replaced, later pairs must not be applied to the result,
    // so swapping two chars works in a single pass
    std::string input = "abba";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'a', 'b'},
        {'b', 'a'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "baab");
}

TEST(FindReplaceCharPairsTest, SpecialCharactersAndDigits) {
    std::string input = "a$b%c123";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'$', 'X'},
        {'%', 'Y'},
        {'1', '2'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "aXbYc223");
}

TEST(FindReplaceCharPairsTest, SomeMatchingPairs) {
    std::string input = "abcdefgh";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'a', 'x'},
        {'z', 'y'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "xbcdefgh");
}

TEST(FindReplaceCharPairsTest, AllMatchingPairs) {
    std::string input = "abab";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'a', 'x'},
        {'b', 'y'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "xyxy");
}

TEST(FindReplaceCharPairsTest, MultipleInstancesOfSearchChars) {
    std::string input = "abcdeabc";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'a', 'x'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "xbcdexbc");
}

TEST(FindReplaceCharPairsTest, IdenticalReplacements) {
    std::string input = "abcabc";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'a', 'a'},
        {'b', 'b'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "abcabc");
}

TEST(FindReplaceCharPairsTest, CaseSensitivity) {
    std::string input = "The Quick Brown";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'T', 't'},
        {'Q', 'q'},
        {'B', 'b'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "the quick brown");
}

TEST(FindReplaceCharPairsTest, UnicodeCharacters) {
    // multibyte utf-8 sequences must pass through untouched when
    // replacing plain ascii chars
    std::string input = "こんにちは 世界!";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {' ', '_'},
        {'!', '?'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "こんにちは_世界?");
}

TEST(FindReplaceCharPairsTest, MultipleReplacementsInARow) {
    std::string input = "abc";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'a', 'x'},
        {'b', 'y'},
        {'c', 'z'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "xyz");
}

TEST(FindReplaceCharPairsTest, RespectOrderOfPairs) {
    // like RespectOrderOfSearchStrings: an earlier pair takes precedence
    // over a later pair with the same search char
    std::string input = "aaa";
    std::vector<std::pair<char, char>> search_replace_pairs = {
        {'a', 'b'},
        {'a', 'c'}
    };
    EXPECT_EQ(find_replace(input, search_replace_pairs), "bbb");
}


// more complex parsing

TEST(ParseSetMetaTest, HandlesSimpleKeyValuePairs) {
    std::string input = "option1=value1;option2=value2";
    auto result = parse_set_meta(input);

    ASSERT_EQ(2, result.size());
    ASSERT_EQ("value1", result["option1"]);
    ASSERT_EQ("value2", result["option2"]);
}

TEST(ParseSetMetaTest, HandlesQuotedValues) {
    std::string input = R"(option1="value1 with spaces";option2='value2 with spaces')";
    auto result = parse_set_meta(input);

    ASSERT_EQ(2, result.size());
    ASSERT_EQ("value1 with spaces", result["option1"]);
    ASSERT_EQ("value2 with spaces", result["option2"]);
}

TEST(ParseSetMetaTest, HandlesValuesWithEqualSigns) {
    std::string input = R"(option1="value=1";option2='value=2 with spaces';option3=value3=extra)";
    auto result = parse_set_meta(input);

    ASSERT_EQ(3, result.size());
    ASSERT_EQ("value=1", result["option1"]);
    ASSERT_EQ("value=2 with spaces", result["option2"]);
    ASSERT_EQ("value3=extra", result["option3"]);
}

TEST(ParseSetMetaTest, HandlesEscapedQuotes) {
    std::string input = R"(option1="value1 \"with escaped\" quotes";option2='value2 \'with escaped\' quotes')";
    auto result = parse_set_meta(input);

    ASSERT_EQ(2, result.size());
    ASSERT_EQ(R"(value1 "with escaped" quotes)", result["option1"]);
    ASSERT_EQ(R"(value2 'with escaped' quotes)", result["option2"]);
}

TEST(ParseSetMetaTest, HandlesEmptyInput) {
    std::string input = "";
    auto result = parse_set_meta(input);

    ASSERT_EQ(0, result.size());
}

std::string which_from(const auto& indexes, const auto& corpus, size_t len = 0) {
    std::string r = "[";
    bool first = true;
    size_t I{0u};
    for(auto index : indexes) {
        if(not first) {
            r += ',';
        }
        r += size_t(index) < corpus.size() ? "'"+corpus.at(index)+"'" : "<invalid:"+std::to_string(index)+">";
        first = false;
        
        if(len > 0u && ++I >= len)
            break;
    }
    
    return r+"] from the corpus";
}

bool compare_to_first_n_elements(const std::vector<int>& vec1, const std::vector<int>& vec2) {
    if (vec1.size() > vec2.size()) {
        return false;
    }

    return std::equal(vec1.begin(), vec1.end(), vec2.begin());
}

bool first_elements_should_contain(const std::vector<int>& vec1, const std::vector<int>& vec2) {
    if (vec1.size() > vec2.size()) {
        return false;
    }
    auto sub = std::vector<int>(vec2.begin(), vec2.begin() + vec1.size());
    for(auto& v : vec1)
        if(not contains(sub, v))
            return false;
    return true;
}

TEST(TextSearchTest, HandlesMultipleWords) {
    std::vector<std::string> corpus = {"apples", "oranges", "apples_oranges"};

    // Test case: search for "apples oranges", should return only "apples_oranges" (index 2)
    auto result = text_search("apples oranges", corpus);
    decltype(result) expected{2, 1, 0};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size());
}

TEST(TextSearchTest, ReturnsLongerStringFirst) {
    std::vector<std::string> corpus = {
        "potoo6511_small_abstract_t-rex_silhouette_black_and_white_minim_d1dd143b-dsg-4ca8-fsd46-fgd43234234.png",
        "640-yolov8n-seg-2023-09-14-10_MouseSourveillance-2-mAP5095_0.93182-mAP50_0.97449.pt",
        "2023-02-21-raspios-bullseye-armhf-lite.img.xz",
        "yolov7-tiny-640p-20230418T075703Z-001.zip",
        "reversals3m_1024_dotbot_20181025_105202.stitched.pv",
        "65MP01_10Kmarching_01_2023-03-29_10-10-24-924.jpg",
        "20230622_ContRamp_60deg_0.5degmin_R1_Myrmica_rubra_C3_C2_1920x1080@20FPS_11-42-01.mp4",
        "640-yolov8n-2023-07-18-13_mais-2-mAP5095_0.94445-mAP50_0.995.pt"
    };

    // Test case: search for "apples oranges", should return only "apples_oranges" (index 2)
    auto result = text_search("yolov8n 640 seg mouse", corpus);
    decltype(result) expected{1,7,3};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size());
}

TEST(TextSearchTest, HandlesSingleWord) {
    std::vector<std::string> corpus = {"apples", "oranges", "apples_oranges"};

    // Test case: search for "apples", should return "apples" (index 0) and "apples_oranges" (index 2)
    auto search = "apples";
    auto result = text_search(search, corpus);
    decltype(result) expected{0, 2};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search '" << search << "'";
}

TEST(TextSearchTest, HandlesSingleCharacter) {
    std::vector<std::string> corpus = {"$"};

    // Test case: search for "apples", should return "apples" (index 0) and "apples_oranges" (index 2)
    auto result = text_search("$", corpus);
    decltype(result) expected{0};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size());
}

TEST(TextSearchTest, HandlesMisspelledWord) {
    std::vector<std::string> corpus = {"apple", "oranges", "apples_oranges"};

    // Test case: search for "organes" (misspelled), should return "oranges" (index 1) and "apples_oranges" (index 2)
    auto result = text_search("organes", corpus);
    decltype(result) expected{1,2};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term 'organes'";
}

TEST(SearchText, HandlesPhrasesWithCommonWords) {
    std::vector<std::string> corpus = {
        "apple pie recipe",
        "banana bread recipe",
        "apple and banana smoothie",
        "banana split",
        "apple and orange juice",
        "orange chicken recipe"
    };

    auto result = text_search("apple banana", corpus);
    decltype(result) expected = {2};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term 'apple banana'";
}

TEST(SearchText, HandlesPaths) {
    std::vector<std::string> corpus = {
        "apple/pie/recipe",
        "/rooted/path/to/folder",
        "/folder/ending/"
    };

    auto input = "rooted banana";
    auto result = text_search(input, corpus);
    decltype(result) expected = {1};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term '"<<input<<"'";
    
    input = "rooted/folder";
    result = text_search(input, corpus);
    expected = {1,2};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term '"<<input<<"'";
}

TEST(SearchText, MatchesPathsCorrectly) {
    std::vector<std::string> corpus = {
        "apple/pie/recipe",
        "/rooted/path/to/folder/2023-02-21-raspios-bullseye-armhf-lite.img.xz",
        "/rooted/path/to/folder/yolov7-tiny-640p-20230418T075703Z-001.zip",
        "/folder/ending/640-yolov8n-seg-2023-09-14-10_MouseSourveillance-2-mAP5095_0.93182-mAP50_0.97449.pt"
    };

    auto input = "640 yolov8n";
    auto result = text_search(input, corpus);
    auto expected = {3,2};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term '"<<input<<"'";
}

TEST(SearchText, EmptyInput) {
    std::vector<std::string> corpus = {
        "apple pie recipe",
        "banana bread recipe",
        "apple and banana smoothie",
        "banana split",
        "apple and orange juice",
        "orange chicken recipe"
    };

    auto result = text_search("", corpus);
    decltype(result) expected = {0,1,2,3,4,5};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term 'aplpe banan'";
}

TEST(SearchText, AlwaysReturnAllItems) {
    std::vector<std::string> corpus = {
        "apple pie recipe",
        "banana bread recipe",
        "apple and banana smoothie",
        "banana split",
        "apple and orange juice",
        "orange chicken recipe"
    };

    auto result = text_search("banana", corpus);
    ASSERT_EQ(result.size(), corpus.size()) << " only returned " << which_from(result, corpus) << " instead of the entire corpus of " << Meta::toStr(corpus);
}

TEST(SearchText, ExactInput) {
    std::vector<std::string> corpus = {
        "apple pie recipe",
        "banana bread recipe",
        "apple and banana smoothie",
        "banana split",
        "apple and orange juice",
        "orange chicken recipe",
        "$"
    };

    auto search_term = "$";
    auto result = text_search(search_term, corpus);
    decltype(result) expected = {6};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term '"<<search_term<<"'";
}

TEST(SearchText, HandlesMultipleMisspellings) {
    std::vector<std::string> corpus = {
        "apple pie recipe",
        "banana bread recipe",
        "apple and banana smoothie",
        "banana split",
        "apple and orange juice",
        "orange chicken recipe"
    };

    auto result = text_search("aplpe banan", corpus);
    decltype(result) expected = {3,2,1};
    ASSERT_TRUE(first_elements_should_contain(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term 'aplpe banan'";
}

TEST(SearchText, HandlesPunctuationAndSpaces) {
    std::vector<std::string> corpus = {
        "apple-pie recipe",
        "banana_bread recipe",
        "apple and banana smoothie",
        "banana split",
        "apple, and orange juice",
        "orange chicken recipe"
    };

    auto result = text_search("apple, banana", corpus);
    decltype(result) expected = {2};
    ASSERT_TRUE(compare_to_first_n_elements(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term 'apple, banana'";
}

TEST(SearchText, HandlesPartialParameterNames) {
    std::vector<std::string> corpus = {
        "track_threshold",
        "track_posture_threshold",
        "track_threshold2",
        "app_version"
    };
    
    {
        auto result = text_search("track_th", corpus);
        decltype(result) expected = {0,2,1};
        ASSERT_TRUE(first_elements_should_contain(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term 'track_th'";
    }
    
    {
        auto result = text_search("track_threshold", corpus);
        decltype(result) expected = {0,2,1};
        ASSERT_TRUE(first_elements_should_contain(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term 'track_threshold'";
    }
}

TEST(SearchText, HandlesPartialWordMatches) {
    std::vector<std::string> corpus = {
        "apple pie recipe",
        "banana bread recipe",
        "apple and banana smoothie",
        "banana split",
        "apple and orange juice",
        "orange chicken recipe",
        "track_threshold",
        "track_posture_threshold",
        "track_threshold2"
    };
    
    {
        auto result = text_search("track_th", corpus);
        decltype(result) expected = {6, 8, 7};
        ASSERT_TRUE(first_elements_should_contain(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term 'track_th'";
    }
    {
        auto result = text_search("rec", corpus);
        decltype(result) expected = {0, 1, 5};
        ASSERT_TRUE(first_elements_should_contain(expected, result)) << "selecting " << which_from(result, corpus, expected.size()) << " from " << Meta::toStr(corpus) << " instead of " << which_from(expected, corpus, expected.size()) << " for search term 'rec'";
    }
    
    
    
}

#ifndef NDEBUG
// Test narrow_cast with warn_on_error
TEST(NarrowCastTest, WarnOnError) {
    EXPECT_NO_THROW({
        int negative_value = -5;
        unsigned int result = narrow_cast<unsigned int>(negative_value, tag::warn_on_error{});
        EXPECT_EQ(result, static_cast<unsigned int>(negative_value));
    });

    EXPECT_NO_THROW({
        int large_value = 100000;
        short result = narrow_cast<short>(large_value, tag::warn_on_error{});
        EXPECT_EQ(result, static_cast<short>(large_value));
    });
}

// Test narrow_cast with fail_on_error
TEST(NarrowCastTest, FailOnError) {
    int negative_value = -5;
    ASSERT_ANY_THROW(narrow_cast<unsigned int>(negative_value, tag::fail_on_error{}));

    int large_value = 100000;
    ASSERT_ANY_THROW(narrow_cast<short>(large_value, tag::fail_on_error{}));
}

// Test narrow_cast without tags
TEST(NarrowCastTest, NoTags) {
    int value = 42;
    short result = narrow_cast<short>(value);
    EXPECT_EQ(result, static_cast<short>(value));

    value = -42;
    result = narrow_cast<short>(value);
    EXPECT_EQ(result, static_cast<short>(value));
}
#endif

bool isWindowsOS() {
#if defined(_WIN32) || defined(_WIN64)
    return true;
#else
    return false;
#endif
}

TEST(PathSerializationTest, CrossOSPath) {
    file::Path path("/unix/style/path");
    
    std::string serialized = Meta::toStr(path);
    
    // Debug output
    Print("Debug Info: Path = ", path.str());
    Print("Serialized: ", serialized);
    
    if (isWindowsOS()) {
        EXPECT_EQ(serialized, "\"\\\\unix\\\\style\\\\path\"");
    } else {
        EXPECT_EQ(serialized, "\"/unix/style/path\"");
    }
}

TEST(PathSerializationTest, WindowsPath) {
    file::Path path("C:\\windows\\style\\path");
    
    std::string serialized = Meta::toStr(path);
    
    // Debug output
    Print("Debug Info: Path = ", path.str());
    Print("Serialized: ", serialized);
    
    if (isWindowsOS()) {
        EXPECT_EQ(serialized, "\"C:\\\\windows\\\\style\\\\path\"");
    } else {
        EXPECT_EQ(serialized, "\"C:/windows/style/path\"");
    }
}

TEST(PathSerializationTest, RoundTripCrossOS) {
    file::Path original_path("/unix/or/windows/path");
    
    std::string serialized = Meta::toStr(original_path);
    file::Path deserialized_path = Meta::fromStr<file::Path>(serialized);
    
    // Debug output
    Print("Debug Info: Original Path = ", original_path.str());
    Print("Serialized: ", serialized);
    Print("Debug Info: Deserialized Path = ", deserialized_path.str());
    
    if (isWindowsOS()) {
        EXPECT_EQ(deserialized_path.str(), "\\unix\\or\\windows\\path");
    } else {
        EXPECT_EQ(deserialized_path.str(), "/unix/or/windows/path");
    }
}

using namespace util;
TEST(ParseArrayParts, BasicTest) {
    auto result = parse_array_parts("a,b,c");
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "a");
    EXPECT_EQ(result[1], "b");
    EXPECT_EQ(result[2], "c");
}

TEST(ParseArrayParts, BasicTest2) {
    auto result = parse_array_parts("[a,b,c]");
    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0], "[a,b,c]");
}

TEST(ParseArrayParts, WithWhiteSpace) {
    auto result = parse_array_parts(" a , b , c ");
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "a");
    EXPECT_EQ(result[1], "b");
    EXPECT_EQ(result[2], "c");
}

TEST(ParseArrayParts, WithNestedBrackets) {
    auto result = parse_array_parts("a, [b,c], {d,e}");
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "a");
    EXPECT_EQ(result[1], "[b,c]");
    EXPECT_EQ(result[2], "{d,e}");
}

TEST(ParseArrayParts, WithEscapedDelimiter) {
    auto result = parse_array_parts(R"(a, "b,c", 'd,e')");
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "a");
    EXPECT_EQ(result[1], R"("b,c")");
    EXPECT_EQ(result[2], R"('d,e')");
}

TEST(ParseArrayParts, SingleValue) {
    auto result = parse_array_parts("a");
    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0], "a");
}

TEST(ParseArrayParts, EmptyString) {
    auto result = parse_array_parts("");
    ASSERT_EQ(result.size(), 0);
}

TEST(ParseArrayParts, OnlyDelimiters) {
    auto result = parse_array_parts(",,");
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "");
    EXPECT_EQ(result[1], "");
    EXPECT_EQ(result[2], "");
}

TEST(ParseArrayParts, WithDifferentTypes) {
    auto result1 = parse_array_parts(std::string("a,b,c"));
    ASSERT_EQ(result1.size(), 3);

    auto result2 = parse_array_parts("a,b,c");
    ASSERT_EQ(result2.size(), 3);

    std::string_view sv("a,b,c");
    auto result3 = parse_array_parts(sv);
    ASSERT_EQ(result3.size(), 3);
}

TEST(LoopArrayParts, MatchesRawArrayParts) {
    const std::pair<std::string_view, std::vector<std::string_view>> cases[] = {
        {"", {}},
        {" \t\r\n ", {}},
        {"single", {"single"}},
        {" a ,\tb , c\n", {"a", "b", "c"}},
        {"[a,b,c]", {"[a,b,c]"}},
        {R"(a,[b,{"c":[1,2]}],(d,e),f)", {"a", R"([b,{"c":[1,2]}])", "(d,e)", "f"}},
        {R"("b,c",'d,e',"",'')", {R"("b,c")", "'d,e'", R"("")", "''"}},
        {R"("b\",c",'d\',e',f)", {R"("b\",c")", R"('d\',e')", "f"}},
        {R"("b\\",'c\\',d)", {R"("b\\")", R"('c\\')", "d"}},
        {R"("[a,b]'",'{c,d}"',e)", {R"("[a,b]'")", R"('{c,d}"')", "e"}},
        {"a，b,c", {"a，b", "c"}},
        {"a,b]", {"a", "b]"}},
        {",a", {"", "a"}},
        {"a, ,b", {"a", "", "b"}},
        {"a,b, ", {"a", "b", ""}},
        {",,", {"", "", ""}}
    };
    for(const auto& [input, expected] : cases) {
        SCOPED_TRACE(input);
        std::vector<std::string_view> parts;
        const auto count = loop_array_parts<',', false>(input, [&](size_t index, std::string_view part) {
            EXPECT_EQ(index, parts.size());
            parts.push_back(part);
        });
        EXPECT_EQ(parts, expected);
        EXPECT_EQ(count, parts.size());
        EXPECT_EQ(parse_array_parts(input), expected);
    }
}

TEST(LoopArrayParts, SupportsCustomDelimiter) {
    std::vector<std::string_view> parts;
    const auto callback = [&](size_t index, std::string_view part) {
        EXPECT_EQ(index, parts.size());
        parts.push_back(part);
    };
    const auto input = R"( a,b ; [c;d] ; "e;f" ; (g;h) ; )";
    const auto count = loop_array_parts<';'>(input, callback);
    EXPECT_EQ(parts, (std::vector<std::string_view>{"a,b", "[c;d]", R"("e;f")", "(g;h)"}));
    EXPECT_EQ(count, parts.size());
    parts.clear();
    const auto raw_count = loop_array_parts<';', false>(input, callback);
    EXPECT_EQ(parts, (std::vector<std::string_view>{"a,b", "[c;d]", R"("e;f")", "(g;h)", ""}));
    EXPECT_EQ(raw_count, parts.size());
}

TEST(LoopArrayParts, CountsOnlyEmittedParts) {
    const std::pair<std::string_view, std::vector<std::string_view>> cases[] = {
        {"", {}},
        {" \t\r\n ", {}},
        {"a", {"a"}},
        {"a,b", {"a", "b"}},
        {"a,b,", {"a", "b"}},
        {"a,b,   ", {"a", "b"}},
        {R"("",'',[],[a,,b],)", {R"("")", "''", "[]", "[a,,b]"}}
    };
    for(const auto& [input, expected] : cases) {
        SCOPED_TRACE(input);
        std::vector<std::string_view> parts;
        const auto count = loop_array_parts(input, [&](size_t index, std::string_view part) {
            EXPECT_EQ(index, parts.size());
            parts.push_back(part);
        });
        EXPECT_EQ(parts, expected);
        EXPECT_EQ(count, parts.size());
    }
}

TEST(LoopArrayParts, RejectsLeadingInteriorAndRepeatedTrailingEmptyParts) {
    for(std::string_view input : {",a", " ,a", "a,,b", "a, ,b", "a,b,,", "a,b, , ", ",", ",,"}) {
        SCOPED_TRACE(input);
        EXPECT_THROW(loop_array_parts(input, [](size_t, std::string_view) {}), illegal_syntax);
    }
}

TEST(LoopArrayParts, BorrowsInputDuringCallback) {
    std::string input = " alpha , beta ";
    const auto check = [&](auto&& source) {
        size_t calls = 0;
        EXPECT_EQ(loop_array_parts(source, [&](size_t index, std::string_view part) {
            EXPECT_EQ(index, calls++);
            EXPECT_EQ(part, index == 0 ? "alpha" : "beta");
            EXPECT_EQ(part.data(), input.data() + (index == 0 ? 1 : 9));
        }), 2u);
        EXPECT_EQ(calls, 2u);
    };
    check(input);
    check(std::as_const(input));
    check(std::string_view(input));
    check(input.c_str());
    const char* null_input = nullptr;
    EXPECT_EQ(loop_array_parts(null_input, [](size_t, std::string_view) { ADD_FAILURE(); }), 0u);

    std::vector<std::string> parts;
    EXPECT_EQ(loop_array_parts(std::string(80, 'a') + ", beta", [&](size_t index, std::string_view part) {
        EXPECT_EQ(index, parts.size());
        parts.emplace_back(part);
    }), 2u);
    EXPECT_EQ(parts, (std::vector<std::string>{std::string(80, 'a'), "beta"}));
}

TEST(LoopArrayParts, PropagatesCallbackException) {
    for(size_t fail_at : {0u, 1u, 2u}) {
        SCOPED_TRACE(fail_at);
        size_t calls = 0;
        EXPECT_THROW(loop_array_parts("a,b,c", [&](size_t index, std::string_view) {
            EXPECT_EQ(index, calls++);
            if(index == fail_at)
                throw std::runtime_error("callback failed");
        }), std::runtime_error);
        EXPECT_EQ(calls, fail_at + 1);
    }
}

TEST(ParseArrayParts, AccessArrayPart) {
    struct TestCase {
        std::string_view input;
        char delimiter;
        std::vector<std::string_view> expected;
    };

    const TestCase cases[] = {
        {"", ',', {}},
        {"single", ',', {"single"}},
        {"a,b,c", ',', {"a", "b", "c"}},
        {" a , b , c ", ',', {"a", "b", "c"}},
        {"  ", ',', {}},
        {",,", ',', {"", "", ""}},
        {"a,,c,", ',', {"a", "", "c", ""}},
        {"[a,b,c]", ',', {"[a,b,c]"}},
        {R"(a, [b,c], {key:"d,e"}, (f,g))", ',',
         {"a", "[b,c]", R"({key:"d,e"})", "(f,g)"}},
        {R"(a, "b,c", 'd,e')", ',', {"a", R"("b,c")", "'d,e'"}},
        {R"("a\",b",tail)", ',', {R"("a\",b")", "tail"}},
        {R"("a\\",tail)", ',', {R"("a\\")", "tail"}},
        {R"('a\',b',tail)", ',', {R"('a\',b')", "tail"}},
        {R"(key: [1,2]: "a:b": (c:d))", ':',
         {"key", "[1,2]", R"("a:b")", "(c:d)"}},
        {std::string_view{"a\0b,c", 5}, ',',
         {std::string_view{"a\0b", 3}, "c"}}
    };

    for(size_t i = 0; i < std::size(cases); ++i) {
        const auto& test = cases[i];
        SCOPED_TRACE(::testing::Message() << "case=" << i);
        for(size_t index = 0; index < test.expected.size(); ++index) {
            SCOPED_TRACE(::testing::Message() << "index=" << index);
            EXPECT_NO_THROW({
                EXPECT_EQ(test.delimiter == ':'
                              ? access_array_part<':'>(test.input, index)
                              : access_array_part<','>(test.input, index),
                          test.expected[index]);
            });
        }
        EXPECT_THROW(test.delimiter == ':'
                         ? access_array_part<':'>(test.input, test.expected.size())
                         : access_array_part<','>(test.input, test.expected.size()),
                     std::invalid_argument);
        EXPECT_THROW(test.delimiter == ':'
                         ? access_array_part<':'>(test.input, test.expected.size() + 1)
                         : access_array_part<','>(test.input, test.expected.size() + 1),
                     std::invalid_argument);
    }

    const std::string_view wrapped = "[alpha, [beta,gamma], omega]";
    EXPECT_NO_THROW({
        EXPECT_EQ(access_array_part(util::truncate(wrapped), 1), "[beta,gamma]");
    });

    std::string source = " first, second , third ";
    EXPECT_NO_THROW({
        auto part = access_array_part(source, 1);
        static_assert(std::is_same_v<decltype(part), std::string_view>);
        EXPECT_EQ(part, "second");
        EXPECT_EQ(part.data(), source.data() + source.find("second"));
        source[source.find("second")] = 'S';
        EXPECT_EQ(part, "Second");
    });

    EXPECT_NO_THROW({
        auto part = access_array_part(std::string("first, second, third"), 1);
        static_assert(std::is_same_v<decltype(part), std::string>);
        EXPECT_EQ(part, "second");
        EXPECT_EQ(access_array_part(std::string("first, second, third"), 2), "third");
    });
}

// ---------------------------------------------------------------------------
// parse_array_parts – return-type selection and lifetime safety
// ---------------------------------------------------------------------------

TEST(ParseArrayPartsReturnTypeTest, CharArrayLiteralReturnsViews)
{
    auto v = util::parse_array_parts("foo,bar,baz");
    static_assert(std::is_same_v<typename decltype(v)::value_type,
                                 std::string_view>,
                  "Expected std::vector<std::string_view>");
    std::vector<std::string_view> expected = {"foo", "bar", "baz"};
    EXPECT_EQ(v, expected);
}

TEST(ParseArrayPartsReturnTypeTest, CStringPointerReturnsViews)
{
    const char* ptr = "foo,bar,baz";
    auto v = util::parse_array_parts(ptr);
    static_assert(std::is_same_v<typename decltype(v)::value_type,
                                 std::string_view>);
    EXPECT_EQ(v, std::vector<std::string_view>({"foo","bar","baz"}));
}

TEST(ParseArrayPartsReturnTypeTest, StringLvalueReturnsViewsAndPointsIntoBuffer)
{
    std::string s = "foo,bar,baz";
    auto v = util::parse_array_parts(s);
    static_assert(std::is_same_v<typename decltype(v)::value_type,
                                 std::string_view>);
    const char* base = s.data();
    const char* end  = base + s.size();
    for (auto sv : v) {
        EXPECT_GE(sv.data(), base);
        EXPECT_LE(sv.data() + sv.size(), end);
    }
    EXPECT_EQ(v, std::vector<std::string_view>({"foo","bar","baz"}));
}

TEST(ParseArrayPartsReturnTypeTest, StringRvalueReturnsOwningStrings)
{
    auto v = util::parse_array_parts(std::string("foo,bar,baz"));
    static_assert(std::is_same_v<typename decltype(v)::value_type,
                                 std::string>,
                  "Expected std::vector<std::string>");
    EXPECT_EQ(v, std::vector<std::string>({"foo","bar","baz"}));
}

TEST(ParseArrayPartsReturnTypeTest, StringViewArgumentReturnsViews)
{
    static_assert(is_viewable<std::string_view>);
    std::string_view sv_in = "foo,bar,baz";
    auto v = util::parse_array_parts(sv_in);
    static_assert(std::is_same_v<typename decltype(v)::value_type, std::string_view>);
    static_assert(std::is_same_v<decltype(v), std::vector<std::string_view>>);
    EXPECT_EQ(v, std::vector<std::string_view>({"foo","bar","baz"}));
}

// ---------------------------------------------------------------------------
// Behavioral edge-cases
// ---------------------------------------------------------------------------

TEST(ParseArrayPartsBehaviorTest, TrailingDelimiterAddsEmptyToken)
{
    auto v = util::parse_array_parts("foo,bar,");
    EXPECT_EQ(v.size(), 3u);
    EXPECT_EQ(v[0], "foo");
    EXPECT_EQ(v[1], "bar");
    EXPECT_TRUE(v[2].empty());          // trailing empty element
}

TEST(ParseArrayPartsBehaviorTest, EmbeddedBracketsOrQuotesAreRespected)
{
    auto v = util::parse_array_parts(R"([1,2],{"x":3},"a,b")");
    static_assert(std::is_same_v<typename decltype(v)::value_type,
                                 std::string_view>);
    std::vector<std::string_view> expected = {"[1,2]", R"({"x":3})", R"("a,b")"};
    EXPECT_EQ(v, expected);
}

TEST(ParseArrayParts, IgnoresDelimiterInsideParentheses)
{
    // Intuitively we want the whole parenthesised expression to stay intact.
    std::string_view input = "(a,b),c";

    // Desired tokens: ["(a,b)", "c"]
    std::vector<std::string_view> expected = {"(a,b)", "c"};

    auto result = parse_array_parts(input);

    ASSERT_EQ(result, expected);
}

TEST(ParseArrayPartsBehaviorTest, HandlesMismatchedClosingBracketGracefully)
{
    auto tokens = parse_array_parts("a,b]");
    std::vector<std::string_view> expected = {"a", "b]"};
    EXPECT_EQ(tokens, expected);
}

TEST(ParseArrayPartsBehaviorTest, EscapedBackslashInsideQuotes)
{
    auto tokens = parse_array_parts(R"(a,"b\\\\,c")");
    std::vector<std::string_view> expected = {"a", R"("b\\\\,c")"};
    EXPECT_EQ(tokens, expected);
}

TEST(ParseArrayPartsBehaviorTest, NestedDifferentQuoteKinds)
{
    auto tokens = parse_array_parts(R"('double inside single', "\"single inside double\"")");
    std::vector<std::string_view> expected = {R"('double inside single')",
                                              R"("\"single inside double\"")"};
    EXPECT_EQ(tokens, expected);
}

TEST(ParseArrayPartsBehaviorTest, FullWidthCommaIsNotDelimiter)
{
    // The middle punctuation is U+FF0C (FULL‑WIDTH COMMA) which must *not* split.
    auto tokens = parse_array_parts("a，b,c");
    std::vector<std::string_view> expected = {"a，b", "c"};
    EXPECT_EQ(tokens, expected);
}

TEST(ParseArrayPartsBehaviorTest, HugeInputWithoutDelimiters)
{
    std::string big(1 << 20, 'x');          // 1 MiB of 'x'
    auto tokens = parse_array_parts(big);
    ASSERT_EQ(tokens.size(), 1u);
    EXPECT_EQ(tokens.front().size(), big.size());
}

// === Meta::fromStr<container<...>> empty-element contract ====================
//
// Contract ("allow trailing only"): when parsing a container string, a single
// trailing empty element (from a trailing delimiter, e.g. "[a,b,]") is tolerated
// and dropped. Any other empty element is illegal and throws illegal_syntax:
//   * interior empties      -> "[a,,b]"
//   * leading empties       -> "[,a]"
//   * a second trailing one -> "[a,b,,]"
//   * the only token empty   -> "[,]"
// This contract is enforced uniformly across vector, deque, array, set and map.

TEST(ContainerEmptyElementContract, VectorTrailingCommaAllowed) {
    EXPECT_EQ(Meta::fromStr<std::vector<int>>("[1,2,]"),
              (std::vector<int>{1, 2}));
}

TEST(ContainerEmptyElementContract, VectorInteriorEmptyThrows) {
    EXPECT_THROW(Meta::fromStr<std::vector<int>>("[1,,2]"), illegal_syntax);
}

TEST(ContainerEmptyElementContract, VectorLeadingEmptyThrows) {
    EXPECT_THROW(Meta::fromStr<std::vector<int>>("[,1,2]"), illegal_syntax);
}

TEST(ContainerEmptyElementContract, VectorDoubleTrailingThrows) {
    EXPECT_THROW(Meta::fromStr<std::vector<int>>("[1,2,,]"), illegal_syntax);
}

TEST(ContainerEmptyElementContract, VectorOnlyCommaThrows) {
    EXPECT_THROW(Meta::fromStr<std::vector<int>>("[,]"), illegal_syntax);
}

TEST(ContainerEmptyElementContract, VectorEmptyContainerOk) {
    EXPECT_EQ(Meta::fromStr<std::vector<int>>("[]"),
              (std::vector<int>{}));
}

TEST(ContainerEmptyElementContract, DequeTrailingCommaAllowed) {
    EXPECT_EQ(Meta::fromStr<std::deque<int>>("[1,2,]"),
              (std::deque<int>{1, 2}));
}

TEST(ContainerEmptyElementContract, DequeInteriorEmptyThrows) {
    EXPECT_THROW(Meta::fromStr<std::deque<int>>("[1,,2]"), illegal_syntax);
}

TEST(ContainerEmptyElementContract, ArrayTrailingCommaAllowed) {
    EXPECT_EQ((Meta::fromStr<std::array<int, 2>>("[1,2,]")),
              (std::array<int, 2>{1, 2}));
}

TEST(ContainerEmptyElementContract, ArrayInteriorEmptyThrows) {
    EXPECT_THROW((Meta::fromStr<std::array<int, 2>>("[1,,2]")), illegal_syntax);
}

TEST(ContainerEmptyElementContract, SetTrailingCommaAllowed) {
    EXPECT_EQ(Meta::fromStr<std::set<int>>("[1,2,]"),
              (std::set<int>{1, 2}));
}

TEST(ContainerEmptyElementContract, SetInteriorEmptyThrows) {
    EXPECT_THROW(Meta::fromStr<std::set<int>>("[1,,2]"), illegal_syntax);
}

TEST(ContainerEmptyElementContract, MapTrailingCommaAllowed) {
    EXPECT_EQ((Meta::fromStr<std::map<std::string, int>>(R"({"a":1,"b":2,})")),
              (std::map<std::string, int>{{"a", 1}, {"b", 2}}));
}

TEST(ContainerEmptyElementContract, MapInteriorEmptyThrows) {
    EXPECT_THROW((Meta::fromStr<std::map<std::string, int>>(R"({"a":1,,"b":2})")),
                 illegal_syntax);
}

TEST(ContainerEmptyElementContract, MapEmptyContainerOk) {
    EXPECT_EQ((Meta::fromStr<std::map<std::string, int>>("{}")),
              (std::map<std::string, int>{}));
}

// The literal example from the contract request: interior empty must throw,
// while the trailing-only variant parses cleanly (whitespace is trimmed).
TEST(ContainerEmptyElementContract, StringVectorInteriorEmptyThrows) {
    EXPECT_THROW(Meta::fromStr<std::vector<std::string>>("[element,element 2,,last,]"),
                 illegal_syntax);
}

TEST(ContainerEmptyElementContract, StringVectorTrailingOnlyAllowed) {
    EXPECT_EQ(Meta::fromStr<std::vector<std::string>>("[element,element 2,last,]"),
              (std::vector<std::string>{"element", "element 2", "last"}));
}

TEST(MetaTest, FixedSizeReadersCheckCardinality) {
    using Pair = std::pair<std::string, std::string>;
    using Tuple = std::tuple<int, std::string>;
    using Array = std::array<int, 2>;
    EXPECT_EQ(Meta::fromStr<Pair>("[,tail]"), (Pair{"", "tail"}));
    EXPECT_EQ(Meta::fromStr<Pair>("[head,]"), (Pair{"head", ""}));
    EXPECT_EQ(Meta::fromStr<Tuple>(R"([3,"a,b"])"), (Tuple{3, "a,b"}));
    EXPECT_EQ(Meta::fromStr<cv::Range>(std::string("[1,3]")), cv::Range(1, 3));
    EXPECT_EQ(Meta::fromStr<cv::Size>("[1,3]"), cv::Size(1, 3));
    EXPECT_EQ(Meta::fromStr<cv::Rect>("[1,2,3,4]"), cv::Rect(1, 2, 3, 4));

    for(const std::string input : {"[]", "[1]", "[1,2,3]"}) {
        SCOPED_TRACE(input);
        EXPECT_THROW(Meta::fromStr<Pair>(input), std::invalid_argument);
        EXPECT_THROW(Meta::fromStr<Tuple>(input), illegal_syntax);
        EXPECT_THROW(Meta::fromStr<Array>(input), std::invalid_argument);
        EXPECT_THROW(Meta::fromStr<cv::Range>(input), std::invalid_argument);
        EXPECT_THROW(Meta::fromStr<cv::Size>(input), std::invalid_argument);
    }
    for(const auto input : {"[]", "[1,2,3]", "[1,2,3,4,5]"}) {
        SCOPED_TRACE(input);
        EXPECT_THROW(Meta::fromStr<cv::Rect>(input), std::invalid_argument);
    }
    EXPECT_THROW(Meta::fromStr<Tuple>("[1,a,]"), illegal_syntax);
    EXPECT_TRUE((Meta::fromStr<std::array<int, 0>>("[]").empty()));
    EXPECT_THROW((Meta::fromStr<std::array<int, 0>>("[1]")), std::invalid_argument);
    EXPECT_EQ(Meta::fromStr<std::tuple<>>("[]"), std::tuple<>{});
    EXPECT_THROW(Meta::fromStr<std::tuple<>>("[1]"), illegal_syntax);
}

TEST(MetaTest, MapReaderPreservesEntryBoundaries) {
    using Map = std::map<std::string, std::string>;
    EXPECT_EQ(Meta::fromStr<Map>(R"({:empty key,"empty value":,"a:b":"c,d",})"),
              (Map{{"", "empty key"}, {"empty value", ""}, {"a:b", "c,d"}}));
    using Nested = std::map<int, std::vector<int>>;
    EXPECT_EQ(Meta::fromStr<Nested>(R"({"1":[2,3,],2:[]})"),
              (Nested{{1, {2, 3}}, {2, {}}}));
    for(const auto input : {"{a}", "{a:b:c}"}) {
        SCOPED_TRACE(input);
        EXPECT_THROW(Meta::fromStr<Map>(input), std::invalid_argument);
    }
}

TEST(ContainerEmptyElementContract, QueuePreservesOrderAndEmptyElementRules) {
    auto values = Meta::fromStr<std::queue<int>>("[3,1,2,]");
    ASSERT_EQ(values.size(), 3u);
    for(const int expected : {3, 1, 2}) {
        EXPECT_EQ(values.front(), expected);
        values.pop();
    }
    EXPECT_TRUE(Meta::fromStr<std::queue<int>>("[]").empty());
    EXPECT_THROW(Meta::fromStr<std::queue<int>>("[1,,2]"), illegal_syntax);
    auto sorted = Meta::fromStr<std::priority_queue<int>>("[1,3,2,]");
    ASSERT_EQ(sorted.size(), 3u);
    EXPECT_EQ(sorted.top(), 3);
}

// === truncate – defensive programming ======================================

TEST(TruncateTests, ThrowsOnMismatchedBraces)
{
    EXPECT_THROW(truncate("{foo]"), illegal_syntax);
}

TEST(TruncateTests, TrimsWhitespaceInsideBraces)
{
    EXPECT_EQ(truncate("{   foo   }"), "foo");
}

TEST(TruncateTests, ThrowsOnNonBracedInput)
{
    EXPECT_THROW(truncate("plain"), illegal_syntax);
}

TEST(TruncateTests, HandlesCurlyBracesInStdString) {
    std::string input = "{test}";
    auto result = truncate(input);
    ASSERT_EQ(result, "test");
}

TEST(TruncateTests, HandlesSquareBracketsInStdString) {
    std::string input = "[test]";
    auto result = truncate(input);
    ASSERT_EQ(result, "test");
}

TEST(TruncateTests, HandlesCurlyBracesInStdStringView) {
    std::string_view input = "{test}";
    auto result = truncate(input);
    ASSERT_EQ(result, "test");
}

TEST(TruncateTests, HandlesSquareBracketsInStdStringView) {
    std::string_view input = "[test]";
    auto result = truncate(input);
    ASSERT_EQ(result, "test");
}

TEST(TruncateTests, HandlesCurlyBracesInConstCharPointer) {
    const char* input = "{test}";
    auto result = truncate(input);
    ASSERT_EQ(result, "test");
}

TEST(TruncateTests, HandlesSquareBracketsInConstCharPointer) {
    const char* input = "[test]";
    auto result = truncate(input);
    ASSERT_EQ(result, "test");
}

TEST(TruncateTests, HandlesCurlyBracesInConstStdString) {
    const std::string input = "{test}";
    auto result = truncate(input);
    ASSERT_EQ(result, "test");
}

TEST(TruncateTests, HandlesSquareBracketsInConstStdString) {
    const std::string input = "[test]";
    auto result = truncate(input);
    ASSERT_EQ(result, "test");
}

TEST(TruncateTests, HandlesNestedCurlyBraces) {
    std::string input = "{{nested}}";
    auto result = truncate(input);
    ASSERT_EQ(result, "{nested}");
}

TEST(TruncateTests, HandlesNestedSquareBrackets) {
    std::string input = "[[nested]]";
    auto result = truncate(input);
    ASSERT_EQ(result, "[nested]");
}

TEST(TruncateTests, HandlesEmptyCurlyBraces) {
    std::string input = "{}";
    auto result = truncate(input);
    ASSERT_EQ(result, "");
}

TEST(TruncateTests, HandlesEmptySquareBrackets) {
    std::string input = "[]";
    auto result = truncate(input);
    ASSERT_EQ(result, "");
}

TEST(TruncateTests, HandlesWhitespaceInCurlyBraces) {
    std::string input = "{  }";
    auto result = truncate(input);
    ASSERT_EQ(result, "");
}

TEST(TruncateTests, HandlesWhitespaceInSquareBrackets) {
    std::string input = "[  ]";
    auto result = truncate(input);
    ASSERT_EQ(result, "");
}

TEST(ToStringTest, BasicTests) {
    EXPECT_EQ(to_string(1.0), "1");
    EXPECT_EQ(to_string(1.01), "1.01");
    EXPECT_EQ(to_string(1.0100000), "1.01");
    EXPECT_EQ(to_string(0.0), "0");
    EXPECT_EQ(to_string(0.1), "0.1");
    EXPECT_EQ(to_string(0.00001), "0.00001");
    EXPECT_EQ(to_string(100.0), "100");
    EXPECT_EQ(to_string(100.01), "100.01");
    EXPECT_EQ(to_string(100.01000), "100.01");
    EXPECT_EQ(to_string(1080.0), "1080");
}

TEST(ToStringTest, NegativeNumbers) {
    EXPECT_EQ(to_string(-1.0), "-1");
    EXPECT_EQ(to_string(-1.01), "-1.01");
    EXPECT_EQ(to_string(-1.0100000), "-1.01");
    EXPECT_EQ(to_string(-0.1), "-0.1");
    EXPECT_EQ(to_string(-0.00001), "-0.00001");
    EXPECT_EQ(to_string(-100.0), "-100");
    EXPECT_EQ(to_string(-100.01), "-100.01");
    EXPECT_EQ(to_string(-100.01000), "-100.01");
}

TEST(ToStringTest, EdgeCases) {
    EXPECT_EQ(to_string(1.00001), "1.00001");
    EXPECT_EQ(to_string(1.99999), "1.99999");
}

TEST(ToStringTest, ExceptionCase) {
    // Assuming the buffer is of size 128 as in your example.
    // Here we test if a really big float that cannot fit in our buffer would throw the exception.
    float bigNumber = 1e40;
    EXPECT_EQ(to_string(bigNumber), "inf");
}

#ifndef trex_use_std_to_chars
TEST(ToStringTest, FormattedFallbackRespectsBufferBounds) {
    std::array<char, 1> buffer{'!'};
    const auto result = cmn::to_chars(buffer.data(), buffer.data() + buffer.size(),
                                    12.0, cmn::chars_format::fixed);
    EXPECT_EQ(result.ec, std::errc::value_too_large);
    EXPECT_EQ(result.ptr, buffer.data());
    EXPECT_EQ(buffer[0], '!');
}
#endif

TEST(ToStringTest, HandleCompileTimeUnsignedInt) {
    // only check using static_assert if not using GCC
#if defined(__GNUC__)
    EXPECT_EQ(to_string(1234), "1234");
    EXPECT_EQ(to_string(0), "0");
#else
    static_assert(to_string(1234) == "1234");
    static_assert(to_string(0) == "0");
#endif
}

TEST(ToStringTest, HandleRunTimeUnsignedInt) {
    std::vector<uint> v{
        9876, 10
    };
    ASSERT_EQ(to_string(v.front()), "9876");
    ASSERT_EQ(to_string(v.back()), "10");
}

TEST(ToStringTest, HandleCompileTimeSignedInt) {
#if defined(__GNUC__)
    EXPECT_EQ(to_string(-1234), "-1234");
    EXPECT_EQ(to_string(0), "0");
#else
    static_assert(to_string(-1234) == "-1234");
    static_assert(to_string(0) == "0");
#endif
}

TEST(ToStringTest, HandleRunTimeSignedInt) {
    ASSERT_EQ(to_string(-9876), "-9876");
    ASSERT_EQ(to_string(-10), "-10");
}

// === to_string(float) – numerics that bite =================================

TEST(ToStringFloatEdgeCase, NegativeZeroNormalisesToZero)
{
    EXPECT_EQ(to_string(-0.0f), "0");
}

TEST(ToStringFloatEdgeCase, PreservesHalfEvenBoundary)
{
    EXPECT_EQ(to_string(1.005f), "1.005");
}

TEST(ToStringFloatEdgeCase, LargeExactIntegerShowsNoDecimal)
{
    constexpr float exact = 16'777'216.0f;   // 2^24 – last exact int in a float
    EXPECT_EQ(to_string(exact), "16777216");
}

// === to_string(int) – extreme range ========================================

TEST(ToStringIntEdgeCase, Int64LimitsRoundTrip)
{
    EXPECT_EQ(to_string(std::numeric_limits<int64_t>::min()), "-9223372036854775808");
    EXPECT_EQ(to_string(std::numeric_limits<int64_t>::max()),  "9223372036854775807");
}

// printto function for gunit automatic printing of conststring_t
namespace cmn::util {
    void PrintTo(const cmn::util::ConstString_t& str, std::ostream* os) {
        *os << str.view();
    }
}

// Test suite for ConstexprString
TEST(ConstexprStringTest, ViewMethod) {
    constexpr ConstString_t myStr("Hello");
    static_assert(myStr.view() == "Hello", "View method failed");
    EXPECT_EQ(myStr.view(), "Hello");
    EXPECT_EQ(myStr.size(), 5);
    EXPECT_EQ(myStr[0], 'H');
    EXPECT_EQ(myStr[1], 'e');
    EXPECT_EQ(myStr[2], 'l');
    EXPECT_EQ(myStr[3], 'l');
    EXPECT_EQ(myStr[4], 'o');
    EXPECT_THROW(myStr[5], std::out_of_range);  // Ensure null terminator at the end
}

TEST(ConstexprStringTest, SizeMethod) {
    constexpr ConstString_t myStr("Hello");
    static_assert(myStr.size() == 5, "Size method failed");
    EXPECT_EQ(myStr.size(), 5);
    EXPECT_THROW(myStr[5], std::out_of_range);  // Ensure null terminator at the end
    static_assert(myStr[5] == 0, "Constant evaluation does not trigger an exception.");
}

TEST(ConstexprStringTest, SquareBracketsOperator) {
    constexpr ConstString_t myStr("Hello");
    static_assert(myStr[1] == 'e', "Square brackets operator failed");
    EXPECT_EQ(myStr[1], 'e');
    EXPECT_THROW(myStr[5], std::out_of_range);  // Ensure null terminator at the end
    static_assert(myStr[5] == 0, "Constant evaluation does not trigger an exception.");
}

TEST(ConstexprStringTest, EqualityOperator) {
    constexpr ConstString_t myStr("Hello");
    constexpr ConstString_t myStr2("Hello");
    static_assert(myStr == myStr2.view(), "Equality operator failed");
    EXPECT_TRUE(myStr == myStr2.view());
    EXPECT_THROW(myStr[5], std::out_of_range);  // Ensure null terminator at the end
    static_assert(myStr[5] == 0, "Constant evaluation does not trigger an exception.");
}

TEST(ConstexprStringTest, ToStringConversion) {
    constexpr ConstString_t myStr("Hello");
    std::string stdStr = static_cast<std::string>(myStr);
    static_assert(myStr == "Hello", "ToString conversion failed");
    EXPECT_EQ(stdStr, "Hello");
    EXPECT_THROW(myStr[5], std::out_of_range);  // Ensure null terminator at the end
    static_assert(myStr[5] == 0, "Constant evaluation does not trigger an exception.");
}

// Additional tests to ensure everything outside the valid range is zero or inaccessible
TEST(ConstexprStringTest, OutOfBoundsAccess) {
    constexpr ConstString_t myStr("Hello");
    EXPECT_EQ(myStr.size(), 5);

    // Check that the elements after the size are zero
    for (size_t i = myStr.size(); i < myStr.capacity(); ++i) {
        EXPECT_EQ(myStr.data()[i], 0);
    }

    // Ensure out-of-bounds access is not possible (depends on implementation, this checks manually)
    EXPECT_THROW(myStr[5], std::out_of_range); // Null terminator at the end
    EXPECT_EQ(myStr.data()[5], 0);
    EXPECT_EQ(myStr.data()[6], 0);
    EXPECT_EQ(myStr.data()[127], 0);  // Last element in the array
}

TEST(ConstexprStringTest, ConstructorFromArray) {
    constexpr const char testStr[] = "Hello";
    constexpr ConstexprString<128> myStr(testStr);
    static_assert(myStr.size() == 5, "Length is incorrect");
    EXPECT_EQ(myStr.size(), 5);
    EXPECT_EQ(myStr.view(), "Hello");
}

TEST(ConstexprStringTest, ConstructorFromStdArray) {
    static_assert(!std::is_constructible_v<ConstString_t, std::array<char, 0>>);
    constexpr std::array<char, 6> testArray = {'H', 'e', 'l', 'l', 'o', '\0'};
    constexpr ConstexprString<128> myStr(testArray);
    static_assert(myStr.size() == 5, "Length is incorrect");
    EXPECT_EQ(myStr.size(), 5);
    EXPECT_EQ(myStr.view(), "Hello");
}

TEST(ConstexprStringTest, ConstructorFromAnotherConstexprString) {
    constexpr const char testStr[] = "World";
    constexpr ConstexprString<128> originalStr(testStr);
    constexpr ConstexprString<128> myStr(originalStr, [](char c) { return c; });
    static_assert(myStr.size() == 5, "Length is incorrect");
    EXPECT_EQ(myStr.size(), 5);
    EXPECT_EQ(myStr.view(), "World");

    constexpr auto full = originalStr.fill<'W'>();
    constexpr ConstexprString<128> full_copy(full, [](char c) { return c; });
    static_assert(full_copy.size() == 128 && full_copy[127] == 'W');
    EXPECT_EQ(full_copy.view(), full.view());
}

TEST(ConstexprStringTest, ConstructorFromArrayWithFunction) {
    constexpr const char testStr[] = "Hello";
    constexpr ConstexprString<128> myStr(testStr, [](char c) { return c == 'e' ? 'E' : c; });
    static_assert(myStr.size() == 5, "Length is incorrect");
    EXPECT_EQ(myStr.size(), 5);
    EXPECT_EQ(myStr.view(), "HEllo");
}

TEST(ConstexprStringTest, DefaultConstructor) {
    constexpr ConstexprString<128> myStr;
    static_assert(myStr.size() == 0, "Length is incorrect");
    EXPECT_EQ(myStr.size(), 0);
    EXPECT_EQ(myStr.view(), "");
}

TEST(ConstexprStringTest, AppendMethod) {
    constexpr const char testStr1[] = "Hello";
    constexpr const char testStr2[] = "World";
    constexpr ConstexprString<128> str1(testStr1);
    constexpr ConstexprString<128> str2(testStr2);
    constexpr auto result = str1.append(str2);
    static_assert(result.size() == 10, "Length is incorrect");
    EXPECT_EQ(result.size(), 10);
    EXPECT_EQ(result.view(), "HelloWorld");
}

TEST(ConstexprStringTest, AppendCharArrayMethod) {
    constexpr const char testStr1[] = "Hello";
    constexpr const char testStr2[] = "World";
    constexpr ConstexprString<128> str1(testStr1);
    constexpr auto result = str1.append(testStr2);
    static_assert(result.size() == 10, "Length is incorrect");
    EXPECT_EQ(result.size(), 10);
    EXPECT_EQ(result.view(), "HelloWorld");
}

TEST(ConstexprStringTest, MixedConcatenationAndDifferentAppendCapacity) {
    constexpr ConstexprString<4> part("ab");
    constexpr ConstexprString<16> mixed("<", part, std::string_view("cd"), ">");
    static_assert(mixed.view() == "<abcd>");
    constexpr auto appended = ConstexprString<16>("prefix").append(part);
    static_assert(appended.view() == "prefixab");
    static_assert(!std::is_constructible_v<ConstString_t, int, const char (&)[2]>);
    EXPECT_EQ(mixed.view(), "<abcd>");
    EXPECT_EQ(appended.view(), "prefixab");
}

TEST(ConstexprStringTest, FillMethod) {
    constexpr const char testStr[] = "Hello";
    constexpr ConstexprString<128> str(testStr);
    constexpr auto result = str.fill<'*'>();
    static_assert(result.size() == 128, "Length is incorrect");
    EXPECT_EQ(result.size(), 128);

    // Check that the elements after the size are zero
    for (size_t i = 0; i < result.capacity(); ++i) {
        EXPECT_EQ(result.data()[i], '*');
    }
}

TEST(ConstexprStringTest, FillMethodWithZeroTermination) {
    constexpr const char testStr[] = "Hello";
    constexpr ConstexprString<128> str(testStr);
    constexpr auto result = str.fill<'\0'>();
    static_assert(result.size() == 0, "Length should be zero when filled with null characters");
    EXPECT_EQ(result.size(), 0);

    // Ensure zero termination and no further modifications
    EXPECT_EQ(result.data()[0], '\0');

    // Check that the elements after the size are zero
    for (size_t i = result.size() + 1; i < result.capacity(); ++i) {
        EXPECT_EQ(result.data()[i], 0);
    }
}

TEST(ConstexprStringTest, ApplyMethod) {
    constexpr const char testStr[] = "Hello";
    constexpr ConstexprString<128> str(testStr);
    constexpr auto result = str.apply([](char c) { return c == 'e' ? 'E' : c; });
    static_assert(result.size() == 5, "Length is incorrect");
    EXPECT_EQ(result.size(), 5);
    EXPECT_EQ(result.view(), "HEllo");

    // Check that the elements after the size are zero
    for (size_t i = result.size(); i < result.capacity(); ++i) {
        EXPECT_EQ(result.data()[i], 0);
    }
}

TEST(ConstexprStringTest, ApplyMethodWithZeroTermination) {
    constexpr const char testStr[] = "Hello";
    constexpr ConstexprString<128> str(testStr);
    
    size_t call_count = 0;
    auto result = str.apply([&call_count](char c) {
        ++call_count;
        return c == 'e' ? 0 : c;
    });

    EXPECT_EQ(result.size(), 1) << "Length should be truncated to the position of the zero termination";
    EXPECT_EQ(result.size(), 1);
    EXPECT_EQ(call_count, 2); // Ensure the lambda is called only for 'H' and 'e'

    // Ensure zero termination and no further modifications
    EXPECT_EQ(result.data()[0], 'H');
    EXPECT_EQ(result.data()[1], '\0'); // Ensure the string remains null-terminated
}

TEST(ConstexprStringTest, ApplyToCapacityMethod) {
    constexpr const char testStr[] = "Hello";
    constexpr ConstexprString<128> str(testStr);
    constexpr auto result = str.apply_to_capacity([](char c) { return c == 0 ? '#' : c; });

    // Check the first few characters and the null terminator space
    //static_assert(result.size() == 128, "Length is incorrect");
    EXPECT_EQ(result.size(), 128);
    EXPECT_EQ(result.view().substr(0,5), "Hello");

    // Check that the elements after the valid characters and applied-to capacity are correct
    for (size_t i = 5; i < result.capacity(); ++i) {
        EXPECT_EQ(result.data()[i], '#') << "Result should have set everything to #(i="<<i<<"): " << result.data()[i];
    }
}


TEST(ToStringTest, ConstExprFloat) {
    static constexpr auto sv0i = to_string(0u);
    static_assert(sv0i == "0", "Zero conversion failed");
    
    static constexpr auto sv1000i = to_string(1000u);
    static_assert(sv1000i == "1000", "1000 conversion failed");
    
    static constexpr auto sv1045i = to_string(1045);
    static_assert(sv1045i == "1045", "1045 conversion failed" );
    
    // Simple whole number
    constexpr auto number = 1.0f;
    static constexpr auto sv = to_string(number);
    static_assert(sv == "1", "Simple whole number conversion failed");
    EXPECT_EQ(sv, "1");
    
    // Zero
    static constexpr auto sv0 = to_string(0.f);
    static_assert(sv0 == "0", "Zero conversion failed");

    // Fractional number, no trailing zeros
    static constexpr auto sv1 = to_string(123.456);
    static_assert(sv1 == "123.456", "Fractional number conversion failed");
    EXPECT_EQ(sv1, "123.456");

    // Fractional number with trailing zeros
    static constexpr auto sv2 = to_string(45.600);
    static_assert(sv2 == "45.6", "Fractional number with trailing zeros conversion failed");
    EXPECT_EQ(sv2, "45.6");

    // Negative number
    static constexpr auto sv3 = to_string(-3.21f);
    static_assert(sv3 == "-3.21", "Negative number conversion failed");
    EXPECT_EQ(sv3, "-3.21");

    // NaN
    static constexpr auto nan_float = std::numeric_limits<float>::quiet_NaN();
    static constexpr auto sv4 = to_string(nan_float);
    static_assert(sv4 == "nan", "NaN conversion failed");

    // Infinity
    static constexpr auto inf_float = std::numeric_limits<float>::infinity();
    static constexpr auto sv5 = to_string(inf_float);
    static_assert(sv5 == "inf", "Infinity conversion failed");

    // Negative infinity
    static constexpr auto neg_inf_float = -std::numeric_limits<float>::infinity();
    static constexpr auto sv6 = to_string(neg_inf_float);
    static_assert(sv6 == "-inf", "Negative infinity conversion failed");
    EXPECT_EQ(sv6, "-inf");
}

using namespace settings;
TEST(HtmlifyTests, EmptyDocument) {
    std::string doc = "";
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, "");
}

TEST(HtmlifyTests, Complex) {
    std::string doc = R"(["/Volumes/Public/work/yolov7-seg.pt","/Volumes/Public/work/yolov7-tiny.pt","/Volumes/Public/work/yolov8l-seg.pt","/Volumes/Public/work/yolov8m-seg.pt","/Volumes/Public/work/yolov8n-seg.pt","/Volumes/Public/work/yolov8n.pt","/Volumes/Public/work/yolov8s-seg.pt","/Volumes/Public/work/yolov8x-seg.pt"])";
    std::string expected = R"([<str>"/Volumes/Public/work/yolov7-seg.pt"</str>,<str>"/Volumes/Public/work/yolov7-tiny.pt"</str>,<str>"/Volumes/Public/work/yolov8l-seg.pt"</str>,<str>"/Volumes/Public/work/yolov8m-seg.pt"</str>,<str>"/Volumes/Public/work/yolov8n-seg.pt"</str>,<str>"/Volumes/Public/work/yolov8n.pt"</str>,<str>"/Volumes/Public/work/yolov8s-seg.pt"</str>,<str>"/Volumes/Public/work/yolov8x-seg.pt"</str>])";
    
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, expected);
}

TEST(HtmlifyTests, QuotedText) {
    std::string doc = "This \"is 'plain' text\".";
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, "This <str>\"is 'plain' text\"</str>.");
}

TEST(HtmlifyTests, PlainText) {
    std::string doc = "This is plain text.";
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, "This is plain text.");
}

TEST(HtmlifyTests, Keywords) {
    std::string doc = "true int";
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, "<key>true</key> <key>int</key>");
}

TEST(HtmlifyTests, NumberFormatting) {
    std::string doc = "123 45.67";
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, "<nr>123</nr> <nr>45.67</nr>");
}

TEST(HtmlifyTests, Links) {
    std::string doc = "`http://example.com`";
    std::string result = htmlify(doc, true);
    ASSERT_EQ(result, "<a href=\"http://example.com\" target=\"_blank\">http://example.com</a>");
}

TEST(HtmlifyTests, Newlines) {
    std::string doc = "Line 1\nLine 2";
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, "Line <nr>1</nr><br/>Line <nr>2</nr>");
}

TEST(HtmlifyTests, Quotations) {
    std::string doc = "'quoted' \"also quoted\"";
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, "<str>'quoted'</str> <str>\"also quoted\"</str>");
}

TEST(HtmlifyTests, Headings) {
    std::string doc = "$Heading$";
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, "<h4>Heading</h4>\n");
}

TEST(HtmlifyTests, UnknownHeadings) {
    std::string doc = "<test>Heading</test>";
    std::string result = htmlify(doc, false);
    ASSERT_EQ(result, "&lt;test&gt;Heading&lt;/test&gt;");
}

TEST(ContainsTest, StringAndChar) {
    std::string s = "hello world";
    ASSERT_TRUE(contains(s, 'e'));
    ASSERT_FALSE(contains(s, 'z'));
}

TEST(ContainsTest, StringAndString) {
    std::string s = "hello world";
    ASSERT_TRUE(contains(s, "world"));
    ASSERT_FALSE(contains(s, "universe"));
}

TEST(ContainsTest, CStringAndChar) {
    const char* s = "hello world";
    ASSERT_TRUE(contains(s, 'e'));
    ASSERT_FALSE(contains(s, 'z'));
}

TEST(ContainsTest, CStringAndCString) {
    const char* s = "hello world";
    ASSERT_TRUE(contains(s, "world"));
    ASSERT_FALSE(contains(s, "universe"));
}

TEST(ContainsTest, StringViewAndChar) {
    std::string_view sv = "hello world";
    ASSERT_TRUE(contains(sv, 'e'));
    ASSERT_FALSE(contains(sv, 'z'));
}

TEST(ContainsTest, StringViewAndStringView) {
    std::string_view sv = "hello world";
    std::string_view needle = "world";
    ASSERT_TRUE(contains(sv, needle));
    ASSERT_FALSE(contains(sv, "universe"));
}

TEST(ContainsTest, EmptyStrings) {
    std::string s = "hello world";
    ASSERT_FALSE(contains(s, ""));
    ASSERT_FALSE(contains("", s));
    ASSERT_FALSE(contains("", ""));
}

TEST(StringLikeViewTest, CharArrayUsesArrayExtent) {
    constexpr char value[] = "abc";
    constexpr char empty[] = "";

    const auto view = string_like_view(value);
    const auto empty_view = string_like_view(empty);

    ASSERT_EQ(view, "abc");
    ASSERT_EQ(view.size(), 3u);
    ASSERT_TRUE(empty_view.empty());
}

TEST(StringLikeViewTest, NonNullTerminatedCharArrayUsesFullExtent) {
    const char value[] = {'a', 'b', 'c'};
    const char needle[] = {'b', 'c'};

    const auto value_view = string_like_view(value);
    const auto needle_view = string_like_view(needle);

    ASSERT_EQ(value_view, "abc");
    ASSERT_EQ(value_view.size(), 3u);
    ASSERT_EQ(needle_view, "bc");
    ASSERT_EQ(needle_view.size(), 2u);
    ASSERT_TRUE(contains(value, needle));
}

TEST(StringLikeViewTest, NullCStringIsEmpty) {
    const char* null_str = nullptr;
    ASSERT_TRUE(string_like_view(null_str).empty());
}

TEST(ContainsTest, NullCStringHandledAsEmpty) {
    const char* null_str = nullptr;
    ASSERT_FALSE(contains(null_str, 'a'));
    ASSERT_FALSE(contains(null_str, "a"));
    ASSERT_FALSE(contains("abc", null_str));
}

template<typename T>
class ContainsTest : public ::testing::TestWithParam<T> {
};

using ContainsTestTypes = ::testing::Types<
    std::tuple<std::string, std::string>,
    std::tuple<std::string, const char*>,
    std::tuple<std::string, std::string_view>,
    std::tuple<std::string, char>,
    std::tuple<const char*, std::string>,
    std::tuple<const char*, const char*>,
    std::tuple<const char*, std::string_view>,
    std::tuple<const char*, char>
>;

TYPED_TEST_SUITE(ContainsTest, ContainsTestTypes);

TYPED_TEST(ContainsTest, EmptyCases) {
    using StrType = typename std::tuple_element<0, TypeParam>::type;
    using NeedleType = typename std::tuple_element<1, TypeParam>::type;

    StrType emptyStr{};
    if constexpr(std::is_same_v<StrType, const char*>)
        emptyStr = "";
    NeedleType emptyNeedle{};
    if constexpr(std::is_same_v<NeedleType, const char*>)
        emptyNeedle = "";
    
    EXPECT_FALSE(contains(emptyStr, emptyNeedle));
    EXPECT_FALSE(contains(emptyStr, "needle"));
    EXPECT_FALSE(contains("haystack", emptyNeedle));
}

TYPED_TEST(ContainsTest, SingleCharacterCases) {
    using StrType = typename std::tuple_element<0, TypeParam>::type;
    using NeedleType = typename std::tuple_element<1, TypeParam>::type;

    StrType str{"a"};
    NeedleType needle;
    if constexpr(std::is_same_v<std::remove_cvref_t<NeedleType>, char>)
        needle = 'a';
    else needle = "a";
    
    EXPECT_TRUE(contains(str, needle));
    EXPECT_FALSE(contains(str, "b"));
}

TYPED_TEST(ContainsTest, LongerCases) {
    using StrType = typename std::tuple_element<0, TypeParam>::type;
    using NeedleType = typename std::tuple_element<1, TypeParam>::type;

    if constexpr(std::is_same_v<std::remove_cvref_t<NeedleType>, char>)
        return;
    else {
        StrType str{"abcdef"};
        NeedleType needle{"cd"};
        
        EXPECT_TRUE(contains(str, needle));
        EXPECT_FALSE(contains(str, "gh"));
    }
}

TYPED_TEST(ContainsTest, StartEndCases) {
    using StrType = typename std::tuple_element<0, TypeParam>::type;
    using NeedleType = typename std::tuple_element<1, TypeParam>::type;

    StrType str{"abcdef"};

    if constexpr(std::is_same_v<std::remove_cvref_t<NeedleType>, char>) {
        NeedleType needleStart{'a'};
        NeedleType needleEnd{'f'};
        EXPECT_TRUE(contains(str, needleStart));
        EXPECT_TRUE(contains(str, needleEnd));
    } else {
        NeedleType needleStart{"ab"};
        NeedleType needleEnd{"ef"};
        EXPECT_TRUE(contains(str, needleStart));
        EXPECT_TRUE(contains(str, needleEnd));
    }
}

TYPED_TEST(ContainsTest, MultipleOccurrences) {
    using StrType = typename std::tuple_element<0, TypeParam>::type;
    using NeedleType = typename std::tuple_element<1, TypeParam>::type;

    StrType str{"abcabcabc"};

    if constexpr(std::is_same_v<std::remove_cvref_t<NeedleType>, char>) {
        NeedleType needle{'a'};
        EXPECT_TRUE(contains(str, needle));
    } else {
        NeedleType needle{"abc"};
        EXPECT_TRUE(contains(str, needle));
    }
}

TYPED_TEST(ContainsTest, AllSameCharacters) {
    using StrType = typename std::tuple_element<0, TypeParam>::type;
    using NeedleType = typename std::tuple_element<1, TypeParam>::type;

    StrType str{"aaaaaa"};

    if constexpr(std::is_same_v<std::remove_cvref_t<NeedleType>, char>) {
        NeedleType needle{'a'};
        EXPECT_TRUE(contains(str, needle));
    } else {
        NeedleType needle{"aaa"};
        EXPECT_TRUE(contains(str, needle));
    }
}

TYPED_TEST(ContainsTest, NeedleLongerThanStr) {
    using StrType = typename std::tuple_element<0, TypeParam>::type;
    using NeedleType = typename std::tuple_element<1, TypeParam>::type;

    StrType str{"short"};

    if constexpr(not std::is_same_v<std::remove_cvref_t<NeedleType>, char>) {
        NeedleType needle{"very long needle"};
        EXPECT_FALSE(contains(str, needle));
    } else {
        // Do nothing, not applicable for char type
    }
}

// Test suite for to_string function template
TEST(ToStringTest, HandleNormalFloat) {
    auto str = to_string(123.456);
    EXPECT_EQ(str, "123.456") << str.view() << " != " << "123.456";
}

TEST(ToStringTest, HandleNaN) {
    float nanValue = std::numeric_limits<float>::quiet_NaN();
    auto str = to_string(nanValue);
    EXPECT_EQ(str, "nan");
}

TEST(ToStringTest, HandleInfinity) {
    float infValue = std::numeric_limits<float>::infinity();
    auto str = to_string(infValue);
    EXPECT_EQ(str, "inf");
}

TEST(ToStringTest, PrecisionTest) {
    auto str = to_string(0.0001);
    EXPECT_EQ(str, "0.0001");
    
    str = to_string(0.00001);
    EXPECT_EQ(str, "0.00001");
    
    str = to_string(0.0001f);
    EXPECT_EQ(str, "0.0001");
    
    str = to_string(9.999999f);
    EXPECT_EQ(str, "9.99999");
    
    str = to_string(9.9999);
    EXPECT_EQ(str, "9.9999");
    
    str = to_string(9.9999f);
    EXPECT_EQ(str, "9.99989"); /// float cant handle this
    
    str = to_string(99.99999);
    EXPECT_EQ(str, "99.99999");
    
    str = to_string(99.99999f);
    EXPECT_EQ(str, "99.99999");
    
    str = to_string(9999.99999999);
    EXPECT_EQ(str, "10000"); /// too many decimals
    
    str = to_string(9999.99999999f);
    EXPECT_EQ(str, "10000"); /// same here
    
    str = to_string(0.99999);
    EXPECT_EQ(str, "0.99999");
    
    str = to_string(1.23456789);
    EXPECT_EQ(str, "1.23456"); /// precision limited to 6 decimal places
    
    str = to_string(-1.23456789);
    EXPECT_EQ(str, "-1.23456"); /// precision limited to 6 decimal places

    str = to_string(1.23456789f);
    EXPECT_EQ(str, "1.23456"); /// same as above but for float

    str = to_string(123456789.0);
    EXPECT_EQ(str, "123456789"); /// scientific notation for large numbers

    str = to_string(1234567.0f);
    EXPECT_EQ(str, "1234567"); /// same as above but for float

    str = to_string(0.000000123456789);
    EXPECT_EQ(str, "0"); /// small number is too small

    str = to_string(0.000000123456789f);
    EXPECT_EQ(str, "0"); /// same as above but for float

    str = to_string(1.0 / 3.0);
    EXPECT_EQ(str, "0.33333"); /// repeating decimal limited to precision

    str = to_string(static_cast<float>(1.0 / 3.0));
    EXPECT_EQ(str, "0.33333"); /// same as above but for float

    str = to_string(2.0 / 3.0);
    EXPECT_EQ(str, "0.66666"); /// another repeating decimal

    str = to_string(static_cast<float>(2.0 / 3.0));
    EXPECT_EQ(str, "0.66666"); /// same as above but for float

    str = to_string(1.7976931348623157e+308); // Max double
    EXPECT_EQ(str, "inf");

    str = to_string(3.4028235e+38f); // Max float
    EXPECT_EQ(str, "inf");
    str = to_string(-3.4028235e+38f); // Max float
    EXPECT_EQ(str, "-inf");

    str = to_string(5e-324); // Min positive double
    EXPECT_EQ(str, "0");

    str = to_string(1.4e-45f); // Min positive float
    EXPECT_EQ(str, "0");

    str = to_string(0.1 + 0.2);
    EXPECT_EQ(str, "0.3"); // Precision test for floating point addition

    str = to_string(0.1f + 0.2f);
    EXPECT_EQ(str, "0.3"); // Same as above for float

    str = to_string(-0.0000001);
    EXPECT_EQ(str, "-0"); // Negative small number

    str = to_string(-0.0000001f);
    EXPECT_EQ(str, "-0"); // Same as above for float
}

TEST(StaticParseTest, crash_label) {
    using namespace gui;
    auto ranges = StaticText::to_tranges(R"(>)");
}

TEST(StaticParseTest, invalid_label) {
    std::string fail = R"(<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.76</i>) (Drawable*)Label<[460.19254,142.63751,843.00757,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.93</i>) (Drawable*)Label<[460.19254,142.63751,843.00757,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.93</i>) (Drawable*)Label<[460.19254,142.63751,843.00757,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.93</i>) (Drawable*)Label<[464.265,144.67377,836.8988,830.7901], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.76</i>) (Drawable*)Label<[464.265,146.71002,836.8988,828.75385], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.72</i>) (Drawable*)Label<[464.265,146.71002,836.8988,828.75385], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.72</i>) (Drawable*)Label<[460.19254,142.63751,843.00757,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.93</i>) (Drawable*)Label<[460.19254,142.63751,843.00757,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.93</i>) (Drawable*)Label<[460.19254,144.67377,843.00757,830.7901], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.89</i>) (Drawable*)Label<[460.19254,144.67377,843.00757,830.7901], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.89</i>) (Drawable*)Label<[460.19254,144.67377,843.00757,830.7901], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.89</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[460.19254,140.60126,840.9713,834.8626], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.93</i>) (Drawable*)Label<[460.19254,140.60126,840.9713,834.8626], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.93</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[460.19254,138.56502,843.00757,836.89886], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=17.01</i>) (Drawable*)Label<[460.19254,138.56502,843.00757,836.89886], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=17.01</i>) (Drawable*)Label<[464.265,140.60126,836.8988,834.8626], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.85</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[464.265,142.63751,836.8988,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.80</i>) (Drawable*)Label<[464.265,140.60126,836.8988,834.8626], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.85</i>) (Drawable*)Label<[462.2288,142.63751,838.93506,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.85</i>) (Drawable*)Label<[462.2288,142.63751,838.93506,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.85</i>) (Drawable*)Label<[460.19254,140.60126,843.00757,834.8626], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.97</i>) (Drawable*)Label<[460.19254,140.60126,843.00757,834.8626], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.97</i>) (Drawable*)Label<[462.2288,142.63751,840.9713,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.89</i>) (Drawable*)Label<[462.2288,142.63751,840.9713,832.82635], '<c><b><nr>1</nr></b>:<unknown:0></c> (p=<i>0.92 s=16.89</i>) (Drawable*)Label<[0,0,0,0], ''>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>'>)";

    using namespace gui;
    auto ranges = StaticText::to_tranges(fail);

}

using namespace cmn::utils;

TEST(StripHtmlTest, NoHtmlTags) {
    std::string input = "This is plain text.";
    std::string expected = "This is plain text.";
    EXPECT_EQ(strip_html(input), expected);
}

TEST(StripHtmlTest, SimpleHtmlTag) {
    std::string input = "Hello <b>World</b>!";
    std::string expected = "Hello World!";
    EXPECT_EQ(strip_html(input), expected);
}

TEST(StripHtmlTest, HtmlComment) {
    std::string input = "Text <!-- comment --> More text";
    std::string expected = "Text  More text";  // Note: extra whitespace remains where comment was removed.
    EXPECT_EQ(strip_html(input), expected);
}

TEST(StripHtmlTest, WithAttributes) {
    std::string input = "<p class=\"text\">Paragraph</p>";
    std::string expected = "Paragraph";
    EXPECT_EQ(strip_html(input), expected);
}

TEST(StripHtmlTest, CStyleStringInput) {
    const char* input = "<div>Content</div>";
    std::string expected = "Content";
    EXPECT_EQ(strip_html(input), expected);
}

TEST(StripHtmlTest, StringViewInput) {
    std::string_view input = "<span>Test</span>";
    std::string expected = "Test";
    EXPECT_EQ(strip_html(input), expected);
}

TEST(StripHtmlTest, EmptyInput) {
    std::string input = "";
    std::string expected = "";
    EXPECT_EQ(strip_html(input), expected);
}

TEST(StripHtmlTest, NestedTagsAndQuotes) {
    std::string input = "Start <div title=\"Example <tag>\">Middle</div> End";
    std::string expected = "Start Middle End";
    EXPECT_EQ(strip_html(input), expected);
}

// ---------------------------------------------------------------------------
// Median – behavioural tests
// ---------------------------------------------------------------------------
TEST(MedianTest, ReturnsInsertedElementOdd) {
    Median<int> m;
    m.addNumber(3);
    m.addNumber(1);
    m.addNumber(2);
    EXPECT_EQ(m.getValue(), 2);              // middle element
}

TEST(MedianTest, ReturnsLowerMedianEven) {
    Median<int> m;
    m.addNumber(4);
    m.addNumber(1);
    m.addNumber(3);
    m.addNumber(2);
    EXPECT_EQ(m.getValue(), 2);              // returns lower median (max‑heap top)
}
TEST(MedianTest, ReturnsInsertedElementOddFloat) {
    Median<float> m;
    m.addNumber(3.5f);
    m.addNumber(1.1f);
    m.addNumber(2.2f);
    EXPECT_EQ(m.getValue(), 2.2f);          // lower median is an inserted value
}

TEST(MedianTest, ReturnsLowerMedianEvenFloat) {
    Median<float> m;
    m.addNumber(4.4f);
    m.addNumber(1.1f);
    m.addNumber(3.3f);
    m.addNumber(2.2f);
    EXPECT_EQ(m.getValue(), 2.2f);          // lower of the two middles
}

TEST(MedianTest, HandlesDuplicates) {
    Median<int> m;
    m.addNumber(5);
    m.addNumber(5);
    m.addNumber(5);
    EXPECT_EQ(m.getValue(), 5);
}

TEST(MedianTest, HandlesNegativeAndPositive) {
    Median<int> m;
    m.addNumber(-1);
    m.addNumber(0);
    m.addNumber(1);
    EXPECT_EQ(m.getValue(), 0);
}

TEST(MedianTest, ThrowsOnEmpty) {
    Median<int> m;
    EXPECT_THROW(m.getValue(), std::runtime_error);
}

TEST(MedianTest, LargeDataset) {
    Median<int> m;
    constexpr int N = 100001;
    for (int i = 0; i < N; ++i) {
        m.addNumber(i);
    }
    EXPECT_EQ(m.getValue(), N / 2);
}

TEST(ConcatTest, Basic) {
    using cmn::utils::concat_views;

    {
        SCOPED_TRACE("literals");
        auto out = concat_views("Hello", ", ", "world");
        EXPECT_EQ(out, "Hello, world");
    }

    {
        SCOPED_TRACE("mixed types");
        std::string a = "A";
        std::string_view b = "B";
        const char* c = "C";
        std::array<std::string_view, 2> arr = {"D", "E"};
        auto out = concat_views(a, b, c, arr, "F");
        EXPECT_EQ(out, "ABCDEF");
    }

    {
        SCOPED_TRACE("containers (vector<string_view>, vector<string>, vector<const char*>)");
        std::vector<std::string_view> v1 = {"foo", "", "bar"};
        std::vector<std::string>      v2 = {"baz", "qux"};
        std::vector<const char*>      v3 = {"-", "quux"};
        auto out = concat_views(v1, v2, v3);
        EXPECT_EQ(out, "foobarbazqux-quux");
    }

    {
        SCOPED_TRACE("initializer_list and array");
        std::initializer_list<std::string_view> il = {"x", "y", "z"};
        EXPECT_EQ(concat_views(il), "xyz");

        std::array<const char*, 3> arr2 = {"A", "B", "C"};
        EXPECT_EQ(concat_views(arr2), "ABC");
    }

    {
        SCOPED_TRACE("rvalue containers");
        EXPECT_EQ(concat_views(std::vector<std::string>{"r", "v"}), "rv");
        EXPECT_EQ(concat_views(std::vector<const char*>{"1","2","3"}), "123");
    }

    {
        SCOPED_TRACE("embedded NULs are preserved");
        std::string s("a\0b", 3);
        auto out = concat_views(s, "c");
        ASSERT_EQ(out.size(), 4u);
        EXPECT_EQ(out[0], 'a');
        EXPECT_EQ(out[1], '\0');
        EXPECT_EQ(out[2], 'b');
        EXPECT_EQ(out[3], 'c');
        EXPECT_EQ(out.substr(0, 3), s);
    }

    {
        SCOPED_TRACE("Unicode (UTF-8 bytes) are copied verbatim");
        const char* s1 = "Gr\xc3\xbc""ezi ";
        const char* s2 = "\xE4\xB8\x96\xE7\x95\x8C"; // "世界"
        auto out = concat_views(s1, s2);
        EXPECT_EQ(out, std::string("Gr\xc3\xbc""ezi ") + "\xE4\xB8\x96\xE7\x95\x8C");
    }

    {
        SCOPED_TRACE("views into larger strings and result independence");
        std::string base = "abcdef";
        std::string_view sv1 = std::string_view(base).substr(1, 2); // "bc"
        std::vector<std::string_view> parts = { std::string_view(base).substr(3, 2) }; // "de"
        auto out = concat_views(sv1, parts, std::string_view(base).substr(5)); // "f"
        EXPECT_EQ(out, "bcdef");

        // result must not alias inputs after the call
        std::string x = "x";
        auto r = concat_views(x);
        x[0] = 'y';
        EXPECT_EQ(r, "x");
    }

    {
        SCOPED_TRACE("zero arguments yields empty string");
        auto out = concat_views();
        EXPECT_TRUE(out.empty());
    }

    {
        SCOPED_TRACE("many pieces stress");
        std::vector<std::string> pieces(100, "x");
        auto out = concat_views(pieces);
        EXPECT_EQ(out, std::string(100, 'x'));
    }
}

TEST(IsInIndexTest, ReturnsMatchingIndex) {
    EXPECT_EQ(is_in_index(7, 7, 8, 9), 0u);
    EXPECT_EQ(is_in_index(8, 7, 8, 9), 1u);
    EXPECT_EQ(is_in_index(9, 7, 8, 9), 2u);
}

TEST(IsInIndexTest, ReturnsFirstIndexForDuplicates) {
    EXPECT_EQ(is_in_index(5, 1, 5, 5, 9), 1u);

    constexpr auto duplicate_index = is_in_index(2, 0, 2, 2, 4);
    static_assert(duplicate_index == 1u);
    EXPECT_EQ(duplicate_index, 1u);
}

TEST(IsInIndexTest, ReturnsNposWhenMissing) {
    constexpr std::size_t npos = static_cast<std::size_t>(-1);

    EXPECT_EQ(is_in_index(10, 7, 8, 9), npos);

    constexpr auto missing_index = is_in_index(std::string_view("missing"),
                                               std::string_view("x"),
                                               std::string_view("y"),
                                               std::string_view("z"));
    static_assert(missing_index == npos);
    EXPECT_EQ(missing_index, npos);
}

TEST(Serialize, TupleName) {
    ASSERT_EQ((Meta::name<std::tuple<int,float>>()), "tuple<int,float>");
}

namespace {
struct ThrowIfCompared {
    bool* was_compared = nullptr;
};

bool operator==(int, const ThrowIfCompared& rhs) {
    if (rhs.was_compared != nullptr) {
        *rhs.was_compared = true;
    }
    throw std::runtime_error("comparison should have been short-circuited");
}
}

TEST(IsInIndexTest, StopsEvaluatingAfterFirstMatch) {
    bool compared_after_match = false;

    EXPECT_NO_THROW({
        EXPECT_EQ(is_in_index(1, 1, ThrowIfCompared{&compared_after_match}), 0u);
    });
    EXPECT_FALSE(compared_after_match);
}

TEST(IsInIndexTest, StopsEvaluatingAfterLaterMatch) {
    bool compared_after_match = false;

    EXPECT_NO_THROW({
        EXPECT_EQ(is_in_index(2, 1, 2, ThrowIfCompared{&compared_after_match}), 1u);
    });
    EXPECT_FALSE(compared_after_match);
}


namespace meter {

template<typename Q>
requires is_instantiation<std::optional, Q>::value
constexpr std::string_view name() {
    static constexpr util::ConstString_t ret("optional<", _Meta::name<typename cmn::remove_cvref<typename Q::value_type>::type>(), ">" );
    return ret.view();
}
}

TEST(MetaTest, OptionalSerializesProperly) {
    ASSERT_EQ(meter::name<cmn::blob::MaybeObjectClass_t>(), "optional<map<uint16,string>>");
    ASSERT_EQ(Meta::name<cmn::blob::MaybeObjectClass_t>(), "optional<map<uint16,string>>");
}

TEST(MetaTest, RejectsParsingIntoSpan) {
    EXPECT_THROW((Meta::fromStr<std::span<const int>>("[1,2]")), std::invalid_argument);
}

TEST(MetaTest, ParsesVectorWithCustomAllocator) {
    using Vector = std::vector<int, NoInitializeAllocator<int>>;
    EXPECT_EQ(Meta::fromStr<Vector>("[1,2,3]"), (Vector{1, 2, 3}));
}

TEST(MetaTest, ParsesIllegalArray) {
    const auto values = Meta::fromStr<IllegalArray<int>>("[1,2,3]");
    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(values[0], 1);
    EXPECT_EQ(values[1], 2);
    EXPECT_EQ(values[2], 3);
    EXPECT_TRUE(Meta::fromStr<IllegalArray<int>>("[]").empty());
    EXPECT_EQ(Meta::toStr(Meta::fromStr<IllegalArray<bool>>("[true,false]")), "[true,false]");
}

TEST(MetaTest, RejectsParsingIntoInitializerList) {
    EXPECT_THROW((Meta::fromStr<std::initializer_list<int>>("[1,2]")), std::invalid_argument);
}

TEST(MetaTest, StringViewRequiresPersistentInput) {
    EXPECT_THROW(Meta::fromStr<std::string_view>(std::string("hello")), std::invalid_argument);
    const std::string input = "hello";
    const auto view = Meta::fromStr<std::string_view>(input);
    EXPECT_EQ(view, input);
    EXPECT_EQ(view.data(), input.data());
}

TEST(MetaTest, NullPointersSerializeSafely) {
    EXPECT_EQ(Meta::toStr(static_cast<int*>(nullptr)), "null");
    EXPECT_EQ(Meta::toStr(static_cast<const char*>(nullptr)), "null");
    EXPECT_EQ(Meta::toStr(std::optional<const char*>{nullptr}), "null");
    EXPECT_EQ(_Meta::toStr<file::Path*>(static_cast<file::Path*>(nullptr)), "null");
}

TEST(MetaTest, FunctionNameSerializesArgumentsAndReturnType) {
    using Function = std::function<int(uint16_t, std::string)>;

    ASSERT_EQ(utils::get_name(Function{}), "function<int(uint16,string)>");
}

TEST(MetaTest, FunctionNameSerializesRecursiveTypes) {
    using Function = std::function<
        std::optional<std::map<uint16_t, std::string>>(
            std::vector<int>,
            std::pair<uint16_t, std::string>,
            std::tuple<int, float>
        )
    >;

    ASSERT_EQ(
        utils::get_name(Function{}),
        "function<optional<map<uint16,string>>(list<int>,pair<uint16,string>,tuple<int,float>)>"
    );
}

TEST(MetaTest, RecursiveTypeNamesSerializeProperly) {
    using VectorOfPairs = std::vector<std::pair<uint16_t, std::string>>;
    using MapOfVectors = std::map<uint16_t, std::vector<std::string>>;
    using Tuple = std::tuple<
        int,
        std::optional<std::map<uint16_t, std::string>>,
        std::vector<std::pair<uint16_t, std::string>>
    >;

    ASSERT_EQ(Meta::name<VectorOfPairs>(), "list<pair<uint16,string>>");
    ASSERT_EQ(Meta::name<MapOfVectors>(), "map<uint16,list<string>>");
    ASSERT_EQ(Meta::name<Tuple>(), "tuple<int,optional<map<uint16,string>>,list<pair<uint16,string>>>");
}

TEST(MetaTest, BasicAndRecursiveNamesAreConstantExpressions) {
    using Map = std::map<int, std::pair<char, const char*>>;
    using Pair = std::pair<int, std::pair<char, long double>>;
    using Function = std::function<void(const Map&)>;
    static_assert(Meta::name<char>() == "char");
    static_assert(Meta::name<long double>() == "long double");
    static_assert(Meta::name<std::tuple<>>() == "tuple<>");
    static_assert(Meta::name<std::array<int, 0>>() == "array<int,0>");
    static_assert(Meta::name<std::array<int, 2>>() == "array<int,2>");
    static_assert(Meta::name<std::array<int, 12>>() == "array<int,12>");
    static_assert(Meta::name<std::vector<std::array<int, 2>>>() == "list<array<int,2>>");
    static_assert(Meta::name<Map>() == "map<int,pair<char,c_str>>");
    static_assert(Meta::name<Pair>() == "pair<int,pair<char,long double>>");
    static_assert(Meta::name<Function>() == "function<void(map<int,pair<char,c_str>>)>");
    static_assert(Meta::name<std::function<void()>>() == "function<void()>");
    EXPECT_EQ(Meta::name<Function>(), utils::get_name(Function{}));
}

namespace {
struct MetaNamedOnly {
    static constexpr std::string_view class_name() { return "named"; }
};

struct MetaUnnamedSerializable {
    std::string toStr() const { return "value"; }
};

struct MetaNamedSerializable : MetaNamedOnly, MetaUnnamedSerializable {};

struct MetaRvalueStringOnly {
    operator std::string() && { return "value"; }
};

struct MetaExplicitString {
    explicit operator std::string() const { return "value"; }
};

struct MetaStringOnlyParser {
    std::string value;
    static MetaStringOnlyParser fromStr(const std::string& str) { return {str}; }
};

struct MetaOverloadedParser {
    std::string value;
    static MetaOverloadedParser fromStr(const std::string& str) { return {str}; }
    static MetaOverloadedParser fromStr(std::string_view str) { return {std::string(str)}; }
};

template<typename T>
concept HasMetaStringConversion = requires(const T& value) { _Meta::toStr(value); };

template<typename T>
concept HasUtilStringConversion = requires(const T& value) { util::to_string(value); };
}

TEST(MetaTest, StringConversionConstraintsMatchConstArgument) {
    static_assert(!HasMetaStringConversion<MetaRvalueStringOnly>);
    static_assert(!HasUtilStringConversion<MetaRvalueStringOnly>);
    static_assert(!HasUtilStringConversion<MetaNamedOnly>);
    EXPECT_EQ(Meta::toStr(MetaExplicitString{}), "\"value\"");
    EXPECT_EQ(util::to_string(MetaExplicitString{}), "\"value\"");
}

TEST(MetaTest, CustomParserAdaptsStringLikeInput) {
    EXPECT_EQ(Meta::fromStr<MetaStringOnlyParser>(std::string_view("value")).value, "value");
    EXPECT_EQ(Meta::fromStr<MetaOverloadedParser>("value").value, "value");
}

TEST(MetaTest, OptionalAndReferenceDispatchUsesUnderlyingType) {
    using Function = std::function<void()>;
    const std::optional<Function> function{Function{}};
    EXPECT_EQ(Meta::toStr(function), "function<void()>");
    EXPECT_EQ(Meta::toStr<const std::optional<Function>&>(function), "function<void()>");
    static_assert(Meta::name<const std::optional<Function>&>() == "optional<function<void()>>");
    static_assert(Meta::name<const std::invalid_argument&>() == "invalid_argument");
    static_assert(Meta::name<std::optional<const char*>>() == "optional<c_str>");
    static_assert(Meta::name<const char* const&>() == "c_str");
    const char* text = "value";
    EXPECT_EQ(Meta::toStr<const char* const&>(text), "\"value\"");
    const std::atomic<int> number{7};
    EXPECT_EQ(Meta::toStr<const std::atomic<int>&>(number), "7");
    EXPECT_EQ(Meta::fromStr<const std::optional<int>&>("7"), std::optional<int>{7});
    EXPECT_EQ(Meta::fromStr<const std::optional<int>&>("null"), std::nullopt);
    EXPECT_THROW(Meta::fromStr<std::optional<Function>>(std::string_view("value")), std::runtime_error);
}

TEST(MetaTest, SmartPointerOverloadsAreDisjointAndComplete) {
    EXPECT_TRUE(Meta::toStr(std::make_shared<MetaNamedOnly>()).starts_with("ptr<?>0x"));
    EXPECT_EQ(Meta::toStr(std::make_shared<MetaNamedSerializable>()), "ptr<named>value");
    EXPECT_EQ(Meta::toStr(std::make_unique<MetaUnnamedSerializable>()), "ptr<?>value");
    EXPECT_EQ(Meta::toStr(std::shared_ptr<MetaNamedSerializable>{}), "ptr<named>null");
    EXPECT_EQ(Meta::toStr(std::unique_ptr<MetaUnnamedSerializable>{}), "ptr<?>null");
}

namespace {

using namespace track::detect;
using track::FrameTags;
using track::BdxIgnoreList;

class PredictionFilterTests : public ::testing::Test {
    sprite::Map saved;

    void SetUp() override {
        GlobalSettings::write([&](Configuration& config) {
            if(config.values.has("detect_classes"))
                config.values.at("detect_classes").get().copy_to(saved);
            config.values["detect_classes"] = blob::MaybeObjectClass_t{};
        });
    }

    void TearDown() override {
        GlobalSettings::write([&](Configuration& config) {
            config.values.erase("detect_classes");
            if(saved.has("detect_classes"))
                saved.at("detect_classes").get().copy_to(config.values);
        });
    }
};

TEST_F(PredictionFilterTests, Basic) {
    SETTING(detect_classes) = cmn::blob::MaybeObjectClass_t {
        cmn::blob::ObjectClass_t {
            {0, "dog"},
            {1, "bird"},
            {2, "fish"},
            {42, "toothbrush"}
        }
    };

    auto filter = PredictionFilter::fromStr(R"([0,2,toothbrush])");
    Print(filter);
    ASSERT_EQ("[0,2,42]", filter.toStr());

    filter = PredictionFilter::fromStr(R"(-[dog,2,toothbrush])");
    Print(filter);
    ASSERT_EQ("-[0,2,42]", filter.toStr());

    filter = PredictionFilter::fromStr(R"(-[dog,2,toothbrush,dog])");
    Print(filter);
    ASSERT_EQ("-[0,2,42]", filter.toStr());

    for(const auto& input : {"[0,2]", "-[0,2]"}) {
        SCOPED_TRACE(input);
        const auto expected = PredictionFilter::fromStr(input);
        EXPECT_NO_THROW({ EXPECT_EQ(PredictionFilter::fromStr(cmn::Meta::toStr(std::string(input))), expected); });
        EXPECT_NO_THROW({ EXPECT_EQ(PredictionFilter::fromStr(glz::write_json(expected.to_json()).value()), expected); });
    }
}

TEST(YOLOFilenameTest, ValidFilenames) {
    EXPECT_TRUE(yolo::is_default_model("yolo11n.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo11n"));
    EXPECT_TRUE(yolo::is_default_model("yolo11n-pose.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo11n-pose"));
    EXPECT_TRUE(yolo::is_default_model("yolo11n-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo11m.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo11m"));
    EXPECT_TRUE(yolo::is_default_model("yolo11m-pose.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo11m-pose"));
    EXPECT_TRUE(yolo::is_default_model("yolo11m-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo11m-seg"));
    EXPECT_TRUE(yolo::is_default_model("yolo11x.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo11x-pose.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo11x-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo26n"));
    EXPECT_TRUE(yolo::is_default_model("yolo26n.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo26n-sem"));
    EXPECT_TRUE(yolo::is_default_model("yolo26n-sem.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov10b.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov10l.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov10m.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov10n.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov10s.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov10x.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov3-sppu.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov3-tinyu.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov3u.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5l6u.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5lu.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5m6u.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5mu.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5n6u.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5nu.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5s6u.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5su.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5x6u.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov5xu.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8l-cls.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8l-human.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8l-obb.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8l-oiv7.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8l-pose.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8l-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8l-v8loader.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8l.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8m-cls.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8m-human.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8m-obb.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8m-oiv7.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8m-pose.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8m-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8m-v8loader.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8m.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8n-cls.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8n-human.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8n-obb.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8n-oiv7.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8n-pose.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8n-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8n-v8loader.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8n.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8s-cls.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8s-human.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8s-obb.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8s-oiv7.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8s-pose.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8s-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8s-v8loader.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8s.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x-cls.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x-human.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x-obb.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x-oiv7.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x-pose-p6.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x-pose.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x-v8loader.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x6-oiv7.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov8x6.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov9c-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov9c.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov9e-seg.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov9e.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov9m.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov9s.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolov9t.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo12345m.pt")); // larger versions drop the v
    EXPECT_TRUE(yolo::is_default_model("yolo80x.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo22b.pt"));
    EXPECT_TRUE(yolo::is_default_model("yolo45l.pt")); // Missing hyphen
    EXPECT_TRUE(yolo::is_default_model("yolo20l-obb.pt")); // Hyphen not allowed in this position
    EXPECT_TRUE(yolo::is_default_model("yolov8x6-500.pt"));
}

TEST(YOLOFilenameTest, InvalidFilenames) {

    EXPECT_FALSE(yolo::is_default_model("yolov8l-world-cc3m.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolov8l-world.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolov8l-worldv2-cc3m.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolov8l-worldv2.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolov8m-world.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolov8m-worldv2.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolov8s-world.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolov8s-worldv2.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolov8x-world.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolov8x-worldv2.pt"));

    EXPECT_FALSE(yolo::is_default_model("yolov7a.pt"));
    EXPECT_FALSE(yolo::is_default_model("yolo10.pt")); // Missing 'v'
    EXPECT_FALSE(yolo::is_default_model("yolo12.pt")); // Missing model size
    EXPECT_FALSE(yolo::is_default_model("yolo26")); // Missing model size
    EXPECT_FALSE(yolo::is_default_model("yolo26.pt")); // Missing model size
    EXPECT_FALSE(yolo::is_default_model("yolov.pt")); // Missing version number
    EXPECT_FALSE(yolo::is_default_model("yolov10.ptx")); // Extra characters after .pt
    EXPECT_FALSE(yolo::is_default_model("yolov10_b.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov10!.pt")); // Special character not allowed
    EXPECT_FALSE(yolo::is_default_model("abc_yolov10.pt")); // Extra prefix not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov10.pt ")); // Trailing space not allowed
    EXPECT_FALSE(yolo::is_default_model(" yolov10.pt")); // Leading space not allowed
    EXPECT_FALSE(yolo::is_default_model("yolovv10.pt")); // Double 'v'
    EXPECT_FALSE(yolo::is_default_model("yolov10-pt")); // Missing dot before 'pt'
    EXPECT_FALSE(yolo::is_default_model("yolov8x6-pose!.pt")); // Special character '!' not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8x- world.pt")); // Space not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov3tiny.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov5mu.px")); // Incorrect extension
    EXPECT_FALSE(yolo::is_default_model("yolov5n_6u.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8n.seg.pt")); // Extra dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8x-world_pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8-l.pt")); // Hyphen not in correct position
    EXPECT_FALSE(yolo::is_default_model("yolo_v8m.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8_x.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov_10b.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov-10l.pt")); // Hyphen not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov10 m.pt")); // Space not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov10n.ptx")); // Incorrect extension
    EXPECT_FALSE(yolo::is_default_model("yolov10x..pt")); // Double dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8l_world.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8lworld.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov8-lworldv2.pt")); // Hyphen not in correct position
    EXPECT_FALSE(yolo::is_default_model("yolov8lworldv2-pt")); // Hyphen not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8lm.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov8mcl.s.pt")); // Extra dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8mpose.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov8m.seg.pt")); // Extra dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8.m-obb.pt")); // Extra dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8mworld.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov8-n.pt")); // Hyphen not allowed in this position
    EXPECT_FALSE(yolo::is_default_model("yolov8n_cls.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8npose.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov8n.seg-pt")); // Extra dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8n.world.pt")); // Extra dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov_8s.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8s_obb.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8s-.pt")); // Hyphen not allowed in this position
    EXPECT_FALSE(yolo::is_default_model("yolov8s_worldpt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8s-worldv2.ptx")); // Incorrect extension
    EXPECT_FALSE(yolo::is_default_model("yolov8-s.pt")); // Hyphen not allowed in this position
    EXPECT_FALSE(yolo::is_default_model("yolov8x_cl.s.pt")); // Extra dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8xworld.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov8x_pose.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8x..seg.pt")); // Double dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8x6.oiv7.pt")); // Extra dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov8x-6-500.pt")); // Hyphen not allowed in this position
    EXPECT_FALSE(yolo::is_default_model("yolov8x6.ptx")); // Incorrect extension
    EXPECT_FALSE(yolo::is_default_model("yolov9c_seg.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov9c.ptx")); // Incorrect extension
    EXPECT_FALSE(yolo::is_default_model("yolov9_e.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov9.e-seg.pt")); // Extra dot not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov9m_.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolov9ms.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov9_t.pt")); // Underscore not allowed
    EXPECT_FALSE(yolo::is_default_model("yolo12-x.pt")); // Hyphen not allowed in this position
    EXPECT_FALSE(yolo::is_default_model("yolo14world.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolo15-pose.ptx")); // Incorrect extension
    EXPECT_FALSE(yolo::is_default_model("yolo100seg.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolo99nworld.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov8xtiny.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov3large.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov1small.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolo11human.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolo100pt")); // Missing dot before 'pt'
    EXPECT_FALSE(yolo::is_default_model("yolo56pose.ptx")); // Incorrect extension
    EXPECT_FALSE(yolo::is_default_model("yolo19seg.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolo100m.ptx")); // Incorrect extension
    EXPECT_FALSE(yolo::is_default_model("yolo77k.pt")); // Missing hyphen
    EXPECT_FALSE(yolo::is_default_model("yolov77n.pt")); // Extra v
    EXPECT_FALSE(yolo::is_default_model("yolo202.ptx")); // Incorrect extension
}

namespace {

std::string json_string(const glz::generic& json) {
    return glz::write_json(json).value();
}

}

TEST(Sam3PromptPayloadTest, FromStrParsesPlainTextPrompt) {
    const auto prompt = Sam3PromptPayload::fromStr("fish");

    ASSERT_EQ(prompt.type(), Sam3PromptType::text);
    ASSERT_TRUE(prompt.has_value());
    EXPECT_EQ(prompt.text(), "fish");
    EXPECT_EQ(prompt.toStr(), "fish");
    EXPECT_EQ(json_string(prompt.to_json()), "\"fish\"");
}

TEST(Sam3PromptPayloadTest, FromStrParsesQuotedTextPrompt) {
    const auto prompt = Sam3PromptPayload::fromStr("\"fish\"");

    ASSERT_EQ(prompt.type(), Sam3PromptType::text);
    ASSERT_TRUE(prompt.has_value());
    EXPECT_EQ(prompt.text(), "fish");
    EXPECT_EQ(prompt.toStr(), "fish");
}

TEST(Sam3PromptPayloadTest, FromStrTrimsAndParsesSingleQuotedTextPrompt) {
    const auto prompt = Sam3PromptPayload::fromStr("  'fish'  ");

    ASSERT_EQ(prompt.type(), Sam3PromptType::text);
    ASSERT_TRUE(prompt.has_value());
    EXPECT_EQ(prompt.text(), "fish");
    EXPECT_EQ(prompt.toStr(), "fish");
    EXPECT_EQ(json_string(prompt.to_json()), "\"fish\"");
}

TEST(Sam3PromptPayloadTest, FromStrParsesPointPromptArray) {
    const auto prompt = Sam3PromptPayload::fromStr("[[1,2],[3,4]]");

    ASSERT_EQ(prompt.type(), Sam3PromptType::points);
    ASSERT_EQ(prompt.points().size(), 2u);
    EXPECT_EQ(prompt.points()[0], Vec2(1, 2));
    EXPECT_EQ(prompt.points()[1], Vec2(3, 4));
    EXPECT_EQ(prompt.toStr(), "[[1,2],[3,4]]");
    EXPECT_EQ(json_string(prompt.to_json()), "[[1,2],[3,4]]");
}

TEST(Sam3PromptPayloadTest, FromStrParsesBoxPromptArray) {
    const auto prompt = Sam3PromptPayload::fromStr("[[10,20,30,40],[50,60,70,80]]");

    ASSERT_EQ(prompt.type(), Sam3PromptType::boxes);
    ASSERT_EQ(prompt.boxes().size(), 2u);
    EXPECT_EQ(prompt.boxes()[0], (Bounds(10, 20, 30, 40)));
    EXPECT_EQ(prompt.boxes()[1], (Bounds(50, 60, 70, 80)));
    EXPECT_EQ(prompt.toStr(), "[[10,20,30,40],[50,60,70,80]]");
    EXPECT_EQ(json_string(prompt.to_json()), "[[10,20,30,40],[50,60,70,80]]");
}

TEST(Sam3PromptPayloadTest, FromStrTrimsArrayPromptWhitespace) {
    const auto prompt = Sam3PromptPayload::fromStr("  [[1,2],[3,4]]  ");

    ASSERT_EQ(prompt.type(), Sam3PromptType::points);
    ASSERT_EQ(prompt.points().size(), 2u);
    EXPECT_EQ(prompt.points()[0], Vec2(1, 2));
    EXPECT_EQ(prompt.points()[1], Vec2(3, 4));
    EXPECT_EQ(prompt.toStr(), "[[1,2],[3,4]]");
}

TEST(Sam3PromptPayloadTest, FromStrTreatsEmptyTextAsNoPayload) {
    const auto prompt = Sam3PromptPayload::fromStr("  ");

    EXPECT_FALSE(prompt.has_value());
    EXPECT_EQ(prompt.type(), Sam3PromptType::none);
    EXPECT_THROW((void)prompt.toStr(), std::exception);
    EXPECT_THROW((void)prompt.to_json(), std::exception);
}

TEST(Sam3PromptPayloadTest, FromStrTreatsEmptyArrayAsNoPayload) {
    const auto prompt = Sam3PromptPayload::fromStr("[]");

    EXPECT_FALSE(prompt.has_value());
    EXPECT_EQ(prompt.type(), Sam3PromptType::none);
    EXPECT_THROW((void)prompt.toStr(), std::exception);
    EXPECT_THROW((void)prompt.to_json(), std::exception);
}

TEST(Sam3PromptPayloadTest, FromStrRejectsMixedArrayShapes) {
    EXPECT_THROW(
        (void)Sam3PromptPayload::fromStr("[[1,2],[3,4,5,6]]"),
        std::exception);
}

TEST(Sam3PromptListTest, FromStrParsesBoxPromptArray) {
    auto list = Meta::fromStr<Sam3PromptList>("['hi i bims',[[25,666],[1234,4567]],[[0,0,200,200],[200,200,210,230]]]");

    Sam3PromptList expected{
        { .value = "hi i bims" },
        { .value = std::vector<Vec2>{Vec2(25,666), Vec2(1234,4567)} },
        { .value = std::vector<Bounds>{{0.f,0.f,200.f,200.f}, {200.f,200.f,210.f,230.f}} }
    };

    ASSERT_EQ(expected.size(), list.size());
    for(auto&& [E, A] : Zip::Zip(expected, list)) {
        ASSERT_EQ(E, A) << E.toStr() << " != " << A.toStr();
        EXPECT_EQ(E.toStr(), A.toStr());
    }

}

TEST(Sam3PromptListTest, ToStrCollapsesSinglePayloadButJsonKeepsArray) {
    const Sam3PromptList list{
        Sam3PromptPayload{ .value = std::string("fish") }
    };

    EXPECT_EQ(list.toStr(), "fish");
    EXPECT_EQ(json_string(list.to_json()), "[\"fish\"]");
}

TEST(Sam3PromptListTest, ToStrKeepsArrayForMultiplePayloads) {
    const Sam3PromptList list{
        Sam3PromptPayload{ .value = std::string("fish") },
        Sam3PromptPayload{ .value = std::vector<Vec2>{Vec2(1, 2)} }
    };

    EXPECT_EQ(list.toStr(), "[fish,[[1,2]]]");
    EXPECT_EQ(json_string(list.to_json()), "[\"fish\",[[1,2]]]");
}

TEST(Sam3PromptsTest, FromStrParseSingle) {
    Sam3Prompts prompts = Meta::fromStr<Sam3Prompts>("['hi i bims',[[25,666],[1234,4567]],[[0,0,200,200],[200,200,210,230]]]");

    Sam3PromptList expected{
        { .value = "hi i bims" },
        { .value = std::vector<Vec2>{Vec2(25,666), Vec2(1234,4567)} },
        { .value = std::vector<Bounds>{{0.f,0.f,200.f,200.f}, {200.f,200.f,210.f,230.f}} }
    };

    Sam3Prompts expected_prompts {
        { Frame_t{}, expected }
    };

    /// check that move is there
    Sam3Prompts other = std::move(prompts);
    prompts = std::move(other);

    ASSERT_EQ(expected_prompts.size(), prompts.size());

    for(auto &&[expected_key, real_key] : Zip::Zip(extract_keys(expected_prompts), extract_keys(prompts))) {
        ASSERT_EQ(expected_key, real_key);
        ASSERT_EQ(expected_prompts.at(expected_key), prompts.at(real_key));
    }
}

TEST(Sam3PromptsTest, FromStrPlainTextPromptString) {
    const Sam3Prompts prompts = Sam3Prompts::fromStr("fish");

    EXPECT_TRUE(prompts.size() == 1u);
    EXPECT_EQ(prompts.toStr(), "fish");
    EXPECT_EQ(json_string(prompts.to_json()), "{\"null\":[\"fish\"]}");
}

TEST(Sam3PromptsTest, ToStrCollapsesSingleGlobalPromptListButJsonKeepsMapShape) {
    const Sam3Prompts prompts{
        { Frame_t{}, Sam3PromptList{ Sam3PromptPayload{ .value = std::string("fish") } } }
    };

    EXPECT_EQ(prompts.toStr(), "fish");
    EXPECT_EQ(json_string(prompts.to_json()), "{\"null\":[\"fish\"]}");
}

TEST(Sam3PromptsTest, ToStr) {
    const Sam3Prompts prompts{
        { 0_f, Sam3PromptList{ Sam3PromptPayload{ .value = std::string("fish") } } }
    };

    EXPECT_EQ(prompts.toStr(), "{0:fish}");
    EXPECT_EQ(json_string(prompts.to_json()), "{\"0\":[\"fish\"]}");
}

TEST(Sam3PromptsTest, FromStr) {
    const Sam3Prompts expected{
        { 0_f, Sam3PromptList{ Sam3PromptPayload{ .value = std::string("fish") } } }
    };

    EXPECT_EQ(Sam3Prompts::fromStr("{0:fish}"), expected);
    EXPECT_EQ(Sam3Prompts::fromStr("{0:'fish'}"), expected);
    EXPECT_EQ(Sam3Prompts::fromStr("{0:[fish]}"), expected);
    EXPECT_EQ(Sam3Prompts::fromStr("{0:['fish']}"), expected);

    const Sam3Prompts multi_expected{
        { 0_f, Sam3PromptList{
            Sam3PromptPayload{ .value = std::string("fish") },
            Sam3PromptPayload{ .value = std::string("human") }
        } }
    };

    EXPECT_EQ(Sam3Prompts::fromStr("{0:[fish,human]}"), multi_expected);

    const Sam3Prompts expected2{
        { Frame_t{}, Sam3PromptList{ Sam3PromptPayload{ .value = std::string("human") } } },
        { 0_f, Sam3PromptList{ Sam3PromptPayload{ .value = std::string("fish") } } },
        { 1_f, Sam3PromptList{ Sam3PromptPayload{ .value = std::vector<Vec2>{{10_F,12_F}} } } }
    };

    EXPECT_EQ(Sam3Prompts::fromStr("{null:human,0:fish,1:[[10,12]]}"), expected2) << "expected " << expected2.toStr() << " got " << Sam3Prompts::fromStr("{null:human,0:fish,1:[[10,12]]}").toStr();
}

TEST(Sam3PromptsTest, EmptyPromptRepositorySerializesAsEmptyObject) {
    const Sam3Prompts prompts;

    EXPECT_TRUE(prompts.empty());
    EXPECT_EQ(prompts.toStr(), "{}");
    EXPECT_EQ(json_string(prompts.to_json()), "{}");
}

TEST(BlobIgnoreTest, ParsedEmptyListsIgnoreNothing) {
    for(const std::string_view input : {"[]", "{}", "[{}]", "[{10:[]},{}]"}) {
        SCOPED_TRACE(input);
        const auto list = BdxIgnoreList::fromStr(input);
        EXPECT_FALSE(list.is_ignored(0_f, pv::bid{0u}));
        EXPECT_FALSE(list.is_ignored(10_f, pv::bid{1u}));
    }

    EXPECT_EQ(BdxIgnoreList::fromStr("[]").toStr(), "[]");
    EXPECT_EQ(BdxIgnoreList::fromStr("{}").toStr(), "[]");
}

TEST(BlobIgnoreTest, LegacyMapBecomesOneEntry) {
    const auto list = BdxIgnoreList::fromStr("{12:[7],0:[0,4000000000],10:[5,2,5]}");

    EXPECT_EQ(list.toStr(), "[{0:[0]},{0:[4000000000]},{10:[2]},{10:[5]},{12:[7]}]");
    EXPECT_TRUE(list.is_ignored(0_f, pv::bid{0u}));
    EXPECT_TRUE(list.is_ignored(0_f, pv::bid{4000000000u}));
    EXPECT_TRUE(list.is_ignored(10_f, pv::bid{2u}));
    EXPECT_TRUE(list.is_ignored(10_f, pv::bid{5u}));
    EXPECT_TRUE(list.is_ignored(12_f, pv::bid{7u}));
    EXPECT_FALSE(list.is_ignored(10_f, pv::bid{7u}));
    EXPECT_FALSE(list.is_ignored(11_f, pv::bid{5u}));
}

TEST(BlobIgnoreTest, AcceptsInnerWhitespaceAndQuotedFrameKeys) {
    const auto list = BdxIgnoreList::fromStr(
        R"([ { "10" : [ 5, 2, 5 ], "12" : [ ] }, { "11" : [ 7 ] } ])");

    EXPECT_EQ(list.toStr(), "[{10:[2,5],12:[]},{11:[7]}]");
    EXPECT_TRUE(list.is_ignored(10_f, pv::bid{2u}));
    EXPECT_TRUE(list.is_ignored(10_f, pv::bid{5u}));
    EXPECT_TRUE(list.is_ignored(11_f, pv::bid{7u}));
    EXPECT_FALSE(list.is_ignored(12_f, pv::bid{7u}));
}

TEST(BlobIgnoreTest, MetaRoundTripPreservesEntriesAndRebuildsLookup) {
    const std::string input = "[{10:[2,5]},{10:[3],11:[7]},{}]";
    const auto original = Meta::fromStr<BdxIgnoreList>(input);
    const auto restored = Meta::fromStr<BdxIgnoreList>(Meta::toStr(original));

    EXPECT_EQ(Meta::toStr(restored), input);
    EXPECT_TRUE(restored.is_ignored(10_f, pv::bid{2u}));
    EXPECT_TRUE(restored.is_ignored(10_f, pv::bid{3u}));
    EXPECT_TRUE(restored.is_ignored(10_f, pv::bid{5u}));
    EXPECT_TRUE(restored.is_ignored(11_f, pv::bid{7u}));
    EXPECT_FALSE(restored.is_ignored(11_f, pv::bid{3u}));
    EXPECT_FALSE(restored.is_ignored(12_f, pv::bid{7u}));
}

TEST(BlobIgnoreTest, ParsedValuesOwnTheirInput) {
    std::string input = "prefix[{10:[2,5]},{11:[7]}]suffix";
    const auto list = BdxIgnoreList::fromStr(std::string_view(input).substr(6, input.size() - 12));
    input.assign(input.size(), 'x');

    EXPECT_EQ(list.toStr(), "[{10:[2,5]},{11:[7]}]");
    EXPECT_TRUE(list.is_ignored(10_f, pv::bid{2u}));
    EXPECT_TRUE(list.is_ignored(11_f, pv::bid{7u}));
}

TEST(BlobIgnoreTest, JsonRoundTripPreservesEntriesAndLookup) {
    const auto original = BdxIgnoreList::fromStr("[{10:[2,5]},{10:[3],11:[7]},{}]");
    const auto value = original.to_json();
    ASSERT_TRUE(value.is_array());
    ASSERT_EQ(value.size(), 3u);
    ASSERT_TRUE(value[2].is_object());
    const auto json = glz::write_json(value);
    ASSERT_TRUE(json.has_value());
    const auto restored = BdxIgnoreList::fromStr(json.value());

    EXPECT_EQ(restored, original);
    EXPECT_EQ(restored.toStr(), "[{10:[2,5]},{10:[3],11:[7]},{}]");
    EXPECT_TRUE(restored.is_ignored(10_f, pv::bid{2u}));
    EXPECT_TRUE(restored.is_ignored(10_f, pv::bid{3u}));
    EXPECT_TRUE(restored.is_ignored(11_f, pv::bid{7u}));
    EXPECT_FALSE(restored.is_ignored(11_f, pv::bid{2u}));
}

TEST(BlobIgnoreTest, RejectsInvalidOuterSyntax) {
    for(const std::string_view input : {
            "", " ", "null", "42", "{10:[1]", "[{10:[1]}", "{10:[1]}]"
        })
    {
        SCOPED_TRACE(input);
        EXPECT_THROW((void)BdxIgnoreList::fromStr(input), std::exception);
    }
}

TEST(BlobIgnoreTest, RejectsMalformedEntries) {
    for(const std::string_view input : {
            "[1]", "{bad:[1]}", "[{10:[bad]}]", "{10:1}",
            "[{10:[1]},,{11:[2]}]", "[{10:[1,,2]}]"
        })
    {
        SCOPED_TRACE(input);
        EXPECT_THROW((void)BdxIgnoreList::fromStr(input), std::exception);
    }
}
TEST(FrameTagTest, QuotedNamesRoundTrip) {
    for(const std::string_view value : {
            "alpha",
            "Alpha 2",
            "review-later",
            "group_one",
            "group one-2"
        })
    {
        const auto tag = FrameTag::fromStr(value);
        EXPECT_NO_THROW({ EXPECT_EQ(FrameTag::fromStr(Meta::toStr(std::string(value))), tag); });
        EXPECT_NO_THROW({ EXPECT_EQ(FrameTag::fromStr(glz::write_json(tag.to_json()).value()), tag); });
    }
}

TEST(FrameTagTest, JsonRoundTripPreservesSimpleTagsInFrameMap) {
    const FrameTags tags{{Frame_t(12u), {FrameTag::fromStr("feeding")}}};
    EXPECT_EQ(FrameTags::fromStr(glz::write_json(tags.to_json()).value()), tags);
}

// Test parsing and serializing an array of literal paths.
TEST(PathArrayTest, ArrayOfStringConstructor) {
    const auto paths = file::PathArray::from_input("[\"path/to/file1\", \"path/to/file2\"]");
    EXPECT_EQ(paths.get_paths().size(), 2);  // Expect two paths
    EXPECT_EQ(paths.get_paths()[0].str(), file::make_path("path", "to", "file1"));  // Check the first path
    EXPECT_EQ(paths.get_paths()[1].str(), file::make_path("path", "to", "file2"));  // Check the second path

    const auto serialized = glz::write_json(paths.to_json()).value();
    const auto loaded = Meta::fromStr<file::PathArray>(serialized);
    ASSERT_EQ(loaded.get_paths().size(), paths.get_paths().size());
    for(size_t i = 0; i < paths.get_paths().size(); ++i)
        EXPECT_EQ(loaded.get_paths()[i].str(), paths.get_paths()[i].str());
}

} // namespace

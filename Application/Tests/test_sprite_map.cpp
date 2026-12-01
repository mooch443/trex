#include <commons.pc.h>
#include "gtest/gtest.h"
#include <misc/SpriteMap.h>

namespace {

TEST(SpritePropertyTests, JsonEqualityUsesValuesAndIgnoresObjectKeyOrder) {
    glz::generic first, reordered;
    ASSERT_EQ(glz::read_json(first, R"({"name":"fish","nested":{"active":true,"values":[1,2]},"empty":null})"), glz::error_code::none);
    ASSERT_EQ(glz::read_json(reordered, R"({"empty":null,"nested":{"values":[1,2],"active":true},"name":"fish"})"), glz::error_code::none);

    cmn::sprite::Property<glz::generic> property("json", first);
    EXPECT_TRUE(property.equals(reordered));

    reordered["nested"]["values"][0] = 2;
    reordered["nested"]["values"][1] = 1;
    EXPECT_FALSE(property.equals(reordered));

    reordered = first;
    reordered["nested"]["active"] = 1;
    EXPECT_FALSE(property.equals(reordered));

    reordered = first;
    reordered.get_object().erase("empty");
    EXPECT_FALSE(property.equals(reordered));

    cmn::sprite::Property<glz::generic> unset;
    EXPECT_FALSE(unset.equals(first));
}

class SpriteMapMoveTests : public testing::TestWithParam<bool> {};

TEST_P(SpriteMapMoveTests, TransfersAttachedGeneralAndPendingCallbacks) {
    using namespace cmn;
    std::vector<std::string> before_writes, after_writes;
    int replaced_callbacks = 0;
    sprite::Map source;
    source.insert("existing", 0);
    source.register_before_write_callback([&](std::string_view name) {
        before_writes.emplace_back(name);
    });
    auto callbacks = source.register_callbacks<sprite::RegisterInit::DONT_TRIGGER>(
        {"existing", "pending"}, [&](std::string_view name) {
            after_writes.emplace_back(name);
        });

    const bool move_assign = GetParam();
    SCOPED_TRACE(move_assign ? "Move assignment replaces an existing map" : "Move construction creates a new map");
    std::unique_ptr<sprite::Map> destination;
    if(move_assign) {
        destination = std::make_unique<sprite::Map>();
        destination->insert("replaced", 0);
        destination->register_before_write_callback([&](std::string_view) {
            ++replaced_callbacks;
        });
        *destination = std::move(source);
    } else {
        destination = std::make_unique<sprite::Map>(std::move(source));
    }

    (*destination)["existing"] = 1;
    // A callback registered for a missing key attaches when the key is inserted after the move.
    destination->insert("pending", 0);
    (*destination)["pending"] = 1;
    destination->insert("new", 0);
    (*destination)["new"] = 1;

    EXPECT_EQ(before_writes, (std::vector<std::string>{"existing", "pending", "new"}));
    EXPECT_EQ(after_writes, (std::vector<std::string>{"existing", "pending"}));
    EXPECT_EQ(replaced_callbacks, 0);
    ASSERT_TRUE(callbacks.is_ready());
    destination->unregister_callbacks(std::move(callbacks));
    (*destination)["existing"] = 2;
    (*destination)["pending"] = 2;
    EXPECT_EQ(after_writes.size(), 2u);

    // Reusing the moved-from map must not invoke the transferred callback.
    source.insert("reused", 0);
    source["reused"] = 1;
    EXPECT_EQ(before_writes.size(), 5u);
}

INSTANTIATE_TEST_SUITE_P(MoveOperations, SpriteMapMoveTests, testing::Bool());

TEST(SpriteMapTests, SelfMovePreservesCallbacks) {
    cmn::sprite::Map map;
    int calls = 0, before_calls = 0;
    map.register_general_callback([&](std::string_view) { ++calls; });
    map.register_before_write_callback([&](std::string_view) { ++before_calls; });
    map.insert("value", 0);
    
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(before_calls, 0);
    
    auto& same = map;
    map = std::move(same);
    
    map["value"] = 1;
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(before_calls, 1);
}

TEST(SpriteMapTests, NewlyCopiedPropertyUsesMapPrintDefault) {
    cmn::sprite::Map source, destination;
    source.insert("frame_rate", 30);
    destination.set_print_by_default(true);

    destination = source;

    EXPECT_TRUE(destination.print_by_default());
    EXPECT_TRUE(destination.at("frame_rate")->do_print());
}

TEST(SpriteMapTests, CopyConstructionInheritsPrintDefault) {
    cmn::sprite::Map source;
    source.insert("frame_rate", 30);
    source.set_print_by_default(true);
    EXPECT_FALSE(source.at("frame_rate")->do_print());

    cmn::sprite::Map copy(source);

    EXPECT_TRUE(copy.print_by_default());
    EXPECT_TRUE(copy.at("frame_rate")->do_print());
}

TEST(SpriteMapTests, MutingExistingPropertiesPreservesPrintDefaultForNewProperties) {
    cmn::sprite::Map map;
    map.set_print_by_default(true);
    map.insert("frame_rate", 30);
    map.insert("gui_run", true);

    map.set_all_print_values_to(false);

    EXPECT_FALSE(map.at("frame_rate")->do_print());
    EXPECT_FALSE(map.at("gui_run")->do_print());
    EXPECT_TRUE(map.print_by_default());
    map.insert("gui_frame", 12);
    EXPECT_TRUE(map.at("gui_frame")->do_print());
}

TEST(SpriteMapTests, CopyAssignmentPreservesBeforeWriteCallbacksOnce) {
    cmn::sprite::Map source, destination;
    source.insert("value", 1);
    destination.insert("value", 0);
    std::vector<int> before_values;
    destination.register_before_write_callback([&](std::string_view name) {
        before_values.push_back(destination.at(name).value<int>());
    });

    for(int next : {2, 3}) {
        destination = source;
        destination["value"] = next;
    }
    EXPECT_EQ(before_values, (std::vector<int>{0, 1, 2, 1}));
}

class CallbackAttachmentMap : public cmn::sprite::Map {
public:
    auto block_callback_attachment() {
        return std::unique_lock{pending_mutex};
    }
};

TEST(SpriteMapTests, AttachesCallbacksBeforePublishingInsertedProperties) {
    CallbackAttachmentMap map;
    int calls = 0;
    map.register_general_callback([&](std::string_view) { ++calls; });
    auto guard = map.block_callback_attachment();
    std::promise<void> started;
    auto inserted = std::async(std::launch::async, [&] {
        started.set_value();
        map.insert("value", 0);
    });
    started.get_future().wait();

    // A property must stay invisible while callback attachment is blocked.
    bool visible = false;
    auto deadline = std::chrono::steady_clock::now() + 100ms;
    while(std::chrono::steady_clock::now() < deadline) {
        if(map.has("value")) {
            visible = true;
            break;
        }
        std::this_thread::yield();
    }

    guard.unlock();
    inserted.get();
    EXPECT_EQ(calls, 1);
    EXPECT_FALSE(visible);
    map["value"] = 1;
    EXPECT_EQ(calls, 2);
}

TEST(SpriteMapTests, InitialCallbackCanRegisterAGeneralCallback) {
    cmn::sprite::Map map;
    int calls = 0, inner_calls = 0;
    auto pending = map.register_callbacks({"value"}, [&](std::string_view) {
        map.register_general_callback([&](std::string_view) {
            ++calls;
        });
        ++inner_calls;
    });
    map.insert("value", 0);
    ASSERT_TRUE(pending.is_ready());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(inner_calls, 1);
    map["value"] = 1;
    EXPECT_EQ(calls, 3);
    EXPECT_EQ(inner_calls, 2);
    map.unregister_callbacks(std::move(pending));
    map["value"] = 1; // value has not changed => no callbacks
    EXPECT_EQ(calls, 3);
    EXPECT_EQ(inner_calls, 2);
    
    // unregistered the outer one, so only the general callbacks receive signal
    map["value"] = 2;
    EXPECT_EQ(calls, 5);
    EXPECT_EQ(inner_calls, 2);
}

}

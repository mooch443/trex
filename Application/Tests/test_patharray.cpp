#include "gtest/gtest.h"

#include <commons.pc.h>
#include <misc/parse_parameter_lists.h>
#include <misc/Timer.h>
#include <file/PathArray.h>
#include <gmock/gmock.h>
#include <misc/Path.h>
#include <misc/detail/WindowsPath.h>
#include <misc/SpriteMap.h>
#include "test_filesystem.h"

using namespace cmn;

namespace cmn::file {
std::ostream& operator<<(std::ostream& os, const file::Path& dt)
{
    os << dt.str();
    return os;
}
}

void PrintTo(const std::vector<file::Path>& params, std::ostream* os) {
    *os << Meta::toStr(params);
}

TEST(SpriteMapTest, Basic) {
    sprite::Map map;
    map.set_print_by_default(true);
    map["value"] = std::optional<int>();
    Print(map.at("value"));
    map["value"] = std::optional<int>(25);
    Print(map.at("value"));
    map["value"].get().set_value_from_string("42");
    Print(map.at("value"));
}

struct TrivialType {
    int value;
    constexpr bool operator!=(const TrivialType& other) const { return value != other.value; }
    constexpr bool operator==(const TrivialType& other) const { return value == other.value; }
    std::string toStr() const { throw std::exception(); }
    static TrivialType fromStr(const std::string&) { throw std::exception(); }
    static consteval std::string_view class_name() { return "TrivialType"; }
    glz::generic to_json() const { throw std::exception(); }
};

struct NonTrivialType {
    std::string value;
    bool operator!=(const NonTrivialType& other) const { return value != other.value; }
    bool operator==(const NonTrivialType& other) const { return value == other.value; }
    std::string toStr() const { throw std::exception(); }
    static NonTrivialType fromStr(const std::string&) { throw std::exception(); }
    static consteval std::string_view class_name() { return "NonTrivialType"; }
    glz::generic to_json() const { throw std::exception(); }
};

struct TrivialTypeWithoutNonEquals {
    int value;
    constexpr bool operator==(const TrivialTypeWithoutNonEquals& other) const { return value == other.value; }
    std::string toStr() const { throw std::exception(); }
    static TrivialTypeWithoutNonEquals fromStr(const std::string&) { throw std::exception(); }
    static consteval std::string_view class_name() { return "TrivialTypeWithoutNonEquals"; }
    glz::generic to_json() const { throw std::exception(); }
};

struct NonTrivialTypeWithoutNonEquals {
    std::string value;
    bool operator==(const NonTrivialTypeWithoutNonEquals& other) const { return value == other.value; }
    std::string toStr() const { throw std::exception(); }
    static NonTrivialTypeWithoutNonEquals fromStr(const std::string&) { throw std::exception(); }
    static consteval std::string_view class_name() { return "NonTrivialTypeWithoutNonEquals"; }
    glz::generic to_json() const { throw std::exception(); }
};

TEST(ValueStoreTest, TrivialTypeWithNotEqualOperator) {
    TrivialType t1{1};
    TrivialType t2{2};

    auto property = sprite::Property("trivial", t1);

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_FALSE(property.assign_if(t2));
}

TEST(ValueStoreTest, NonTrivialTypeWithNotEqualOperator) {
    NonTrivialType t1{"Hello"};
    NonTrivialType t2{"World"};

    auto property = sprite::Property("nontrivial", t1);

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_FALSE(property.assign_if(t2));
}

TEST(ValueStoreTest, TrivialTypeWithoutNotEqualOperator) {
    TrivialTypeWithoutNonEquals t1{1};
    TrivialTypeWithoutNonEquals t2{2};

    auto property = sprite::Property("simple", t1);

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t1));
}

TEST(ValueStoreTest, NonTrivialTypeWithoutNotEqualOperator) {
    NonTrivialTypeWithoutNonEquals t1{"Hello"};
    NonTrivialTypeWithoutNonEquals t2{"World"};

    auto property = sprite::Property("complex", t1);

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t1));
}

// Edge case: Same initial value
TEST(ValueStoreTest, TrivialTypeSameInitialValue) {
    TrivialType t1{1};

    auto property = sprite::Property("trivial", t1);

    EXPECT_FALSE(property.assign_if(t1));
}

// Edge case: Assign to itself for non-trivial type
TEST(ValueStoreTest, NonTrivialTypeAssignToItself) {
    NonTrivialType t1{"Hello"};

    auto property = sprite::Property("nontrivial", t1);

    EXPECT_FALSE(property.assign_if(t1));
}

// Edge case: Assign if initial value is default
TEST(ValueStoreTest, TrivialTypeDefaultInitialValue) {
    TrivialType t2{2};

    auto property = sprite::Property<TrivialType>("trivial");

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_FALSE(property.assign_if(t2));
}

// Edge case: Non-trivial type default initial value
TEST(ValueStoreTest, NonTrivialTypeDefaultInitialValue) {
    NonTrivialType t2{"World"};

    auto property = sprite::Property<NonTrivialType>("nontrivial");

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_FALSE(property.assign_if(t2));
}

// Multiple assignments
TEST(ValueStoreTest, TrivialTypeMultipleAssignments) {
    TrivialType t1{1};
    TrivialType t2{2};
    TrivialType t3{3};

    auto property = sprite::Property("trivial", t1);

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t3));
    EXPECT_FALSE(property.assign_if(t3));
}

TEST(ValueStoreTest, NonTrivialTypeMultipleAssignments) {
    NonTrivialType t1{"Hello"};
    NonTrivialType t2{"World"};
    NonTrivialType t3{"Test"};

    auto property = sprite::Property("nontrivial", t1);

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t3));
    EXPECT_FALSE(property.assign_if(t3));
}

// TrivialTypeWithoutNonEquals initial and subsequent assignment
TEST(ValueStoreTest, TrivialTypeWithoutNonEqualsInitialAssignment) {
    TrivialTypeWithoutNonEquals t1{1};
    TrivialTypeWithoutNonEquals t2{2};

    auto property = sprite::Property("simple", t1);

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t1));
    EXPECT_TRUE(property.assign_if(t2));
}

// NonTrivialTypeWithoutNonEquals initial and subsequent assignment
TEST(ValueStoreTest, NonTrivialTypeWithoutNonEqualsInitialAssignment) {
    NonTrivialTypeWithoutNonEquals t1{"Hello"};
    NonTrivialTypeWithoutNonEquals t2{"World"};

    auto property = sprite::Property("complex", t1);

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t1));
    EXPECT_TRUE(property.assign_if(t2));
}

TEST(ValueStoreTest, SpecialCase) {
    Size2 t1{};
    Size2 t2{1920, 1080};

    auto property = sprite::Property("complex", t1);

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t1));
    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_FALSE(property.assign_if(t2));
    EXPECT_FALSE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t1));
    EXPECT_TRUE(property.assign_if(t2));
    
    EXPECT_EQ(property.value(), t2);
}

TEST(ValueStoreTest, SpecialCaseInMap) {
    sprite::Map map;
    
    Size2 t1{};
    Size2 t2{1920, 1080};

    map["complex"] = t1;
    
    auto& property = map["complex"].get().toProperty<Size2>();

    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t1));
    EXPECT_TRUE(property.assign_if(t2));
    EXPECT_FALSE(property.assign_if(t2));
    EXPECT_FALSE(property.assign_if(t2));
    EXPECT_TRUE(property.assign_if(t1));
    EXPECT_TRUE(property.assign_if(t2));
    
    EXPECT_EQ(property.value(), t2);
    
    map["complex"] = t1;
    EXPECT_EQ(map.at("complex").value<Size2>(), t1);
    
    map["complex"] = t2;
    EXPECT_EQ(map.at("complex").value<Size2>(), t2);
}

using namespace cmn::file;
bool matched;
using namespace cmn;

#ifndef NDEBUG
// Integer to Integer Conversions
TEST(NarrowCast, IntToIntSameSignedness) {
    EXPECT_TRUE(check_narrow_cast<int32_t>(12345L));  // long to int, within range
    EXPECT_TRUE(check_narrow_cast<int16_t>(-12345));  // int to short, within range
    int64_t largeUnsigned = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    EXPECT_FALSE(check_narrow_cast<int32_t>(largeUnsigned));  // uint32_t to int, out of range
}

TEST(NarrowCast, SignedToUnsigned) {
    EXPECT_TRUE(check_narrow_cast<uint32_t>(12345));  // int to uint32_t, positive value
    EXPECT_FALSE(check_narrow_cast<uint32_t>(-1));  // int to uint32_t, negative value
}

TEST(NarrowCast, UnsignedToSigned) {
    EXPECT_TRUE(check_narrow_cast<int>(12345u));  // uint32_t to int, within range
    EXPECT_FALSE(check_narrow_cast<int>(std::numeric_limits<uint32_t>::max()));  // uint32_t to int, out of range
}

TEST(NarrowCast, FloatInfToDoubleInf) {
    EXPECT_TRUE(std::isinf(narrow_cast<double>(std::numeric_limits<float>::infinity())));  // uint32_t to int, within range
    EXPECT_TRUE(std::isinf(narrow_cast<float>(std::numeric_limits<double>::infinity())));  // uint32_t to int, out of range
}

// Floating-Point to Integer Conversions
TEST(NarrowCast, FloatToSignedInt) {
    EXPECT_TRUE(check_narrow_cast<int>(12345.67f));  // float to int, within range
    EXPECT_TRUE(check_narrow_cast<int>(-12345.67f));  // float to int, within range
    EXPECT_FALSE(check_narrow_cast<int>(static_cast<float>(std::numeric_limits<int>::max()) + 10000.0f));  // float to int, out of range
}

TEST(NarrowCast, FloatToUnsignedInt) {
    EXPECT_TRUE(check_narrow_cast<uint32_t>(12345.67f));  // float to uint32_t, within range
    EXPECT_FALSE(check_narrow_cast<uint32_t>(-1.0f));  // float to uint32_t, negative
    EXPECT_FALSE(check_narrow_cast<uint32_t>(static_cast<float>(std::numeric_limits<uint32_t>::max()) + 10000.0f));  // float to uint32_t, out of range
}

// Integer to Floating-Point Conversions
TEST(NarrowCast, SignedIntToFloat) {
    EXPECT_TRUE(check_narrow_cast<float>(12345));  // int to float, within range
    EXPECT_TRUE(check_narrow_cast<float>(-12345));  // int to float, within range
}

TEST(NarrowCast, UnsignedIntToFloat) {
    EXPECT_TRUE(check_narrow_cast<float>(12345u));  // uint32_t to float, within range
}

// Floating-Point to Floating-Point Conversions
TEST(NarrowCast, FloatToDouble) {
    EXPECT_TRUE(check_narrow_cast<double>(123.456f));  // float to double, valid conversion
    EXPECT_TRUE(check_narrow_cast<double>(-123.456f));  // float to double, valid conversion
}

// Edge Cases
TEST(NarrowCast, EdgeCases) {
    EXPECT_FALSE(check_narrow_cast<int>(static_cast<int64_t>(std::numeric_limits<int64_t>::min())));  // long to int, out of range
    EXPECT_FALSE(check_narrow_cast<int>(static_cast<int64_t>(std::numeric_limits<int64_t>::max())));  // long to int, out of range
    EXPECT_TRUE(check_narrow_cast<long>(std::numeric_limits<int>::min()));  // int to long, within range
    EXPECT_TRUE(check_narrow_cast<long>(std::numeric_limits<int>::max()));  // int to long, within range
}

#endif

TEST(PathArrayTest, AddPath) {
#if defined(_WIN32)
    const auto pa = file::PathArray::from_files({"C:\\path\\to\\file1", "C:\\path\\to\\file2"});
#else
    const auto pa = file::PathArray::from_files({"/path/to/file1", "/path/to/file2"});
#endif
    EXPECT_FALSE(pa.empty());
}

TEST(PathArrayTest, IteratorBeginAndEnd) {
#if defined(_WIN32)
    const auto pa = file::PathArray::from_files({"C:\\path\\to\\file1", "C:\\path\\to\\file2"});
#else
    const auto pa = file::PathArray::from_files({"/path/to/file1", "/path/to/file2"});
#endif
    ASSERT_EQ(pa.size(), 2u);
    auto it = pa.begin();
#if defined(_WIN32)
    EXPECT_EQ(it->str(), "C:\\path\\to\\file1"); // Assuming file::Path has a str() function to return its string representation
#else
    EXPECT_EQ(it->str(), "/path/to/file1"); // Assuming file::Path has a str() function to return its string representation
#endif
    ++it;
#if defined(_WIN32)
    EXPECT_EQ(it->str(), "C:\\path\\to\\file2");
#else
    EXPECT_EQ(it->str(), "/path/to/file2");
#endif
}

TEST(PathArrayTest, GetPaths) {
#if defined(_WIN32)
    const auto pa = file::PathArray::from_files({"C:\\path\\to\\file1"});
#else
    const auto pa = file::PathArray::from_files({"/path/to/file1"});
#endif
    const auto& paths = pa.get_paths();
    ASSERT_EQ(paths.size(), 1);
#if defined(_WIN32)
    EXPECT_EQ(paths[0].str(), "C:\\path\\to\\file1"); // Again, assuming file::Path has a str() function
#else
    EXPECT_EQ(paths[0].str(), "/path/to/file1"); // Again, assuming file::Path has a str() function
#endif
}

TEST(PathArrayTest, ConstructorAndEmpty) {
    // Custom mock filesystem for this specific test case
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
            // Mock implementation specific to this test
            return {};
        }

        bool is_folder(const file::Path& ) const override {
            // Mock implementation specific to this test
            return true;
        }
        
        bool exists(const file::Path& ) const override {
            // Mock implementation specific to this test
            return false;
        }
    };

    // Using local mock filesystem
    file::_PathArray<LocalMockFilesystem> pa;
    EXPECT_TRUE(pa.resolves_to_empty());
}

template<typename FS>
std::vector<file::Path> resolve_paths_artificially(std::string pattern) {
    return file::_PathArray<FS>::from_input(pattern).resolve_if({}).get_paths();
}

TEST(PathArrayTest, ParsePath) {
    // Custom mock filesystem for this specific test case
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
            // Mock implementation specific to this test
#if defined(_WIN32)
            return { file::Path("C:\\path\\to\\file00"), file::Path("C:\\path\\to\\file01"), file::Path("C:\\path\\to\\file02") };
#else
            return { file::Path("/path/to/file00"), file::Path("/path/to/file01"), file::Path("/path/to/file02") };
#endif
        }

        bool is_folder(const file::Path& ) const override {
            // Mock implementation specific to this test
            return true;
        }
        
        bool exists(const file::Path& path) const override {
            // Mock implementation specific to this test
            return contains(find_files(""), path);
        }
    };

    // Custom mock filesystem for this specific test case
    LocalMockFilesystem mockFs;

#if defined(_WIN32)
    Print("Parsing path: C:\\path\\to\\file%0.2d => ", mockFs.find_files(""));
    const auto source = file::_PathArray<LocalMockFilesystem>::from_input("C:\\path\\to\\file%0.2d");
#else
    Print("Parsing path: /path/to/file%0.2d => ", mockFs.find_files(""));
    const auto source = file::_PathArray<LocalMockFilesystem>::from_input("/path/to/file%0.2d");
#endif
    ASSERT_TRUE(source.expression().has_value()) << "Pattern input must remain scalar until resolution.";
    ASSERT_TRUE(source.contains_patterns()) << "The numbered pattern %0.2d must be recognized.";
    auto parsed_paths = source.resolve_if().get_paths();
    ASSERT_EQ(parsed_paths.size(), 3u) << Meta::toStr(parsed_paths);
#if defined(_WIN32)
    EXPECT_EQ(parsed_paths[0].str(), "C:\\path\\to\\file00");
    EXPECT_EQ(parsed_paths[1].str(), "C:\\path\\to\\file01");
    EXPECT_EQ(parsed_paths[2].str(), "C:\\path\\to\\file02");
#else
    EXPECT_EQ(parsed_paths[0].str(), "/path/to/file00");
    EXPECT_EQ(parsed_paths[1].str(), "/path/to/file01");
    EXPECT_EQ(parsed_paths[2].str(), "/path/to/file02");
#endif

#if defined(_WIN32)
    Print("Parsing path: C:\\path\\to\\file%1.2d => ", mockFs.find_files(""));
    parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("C:\\path\\to\\file%1.2d");
#else
    Print("Parsing path: /path/to/file%1.2d => ", mockFs.find_files(""));
    parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("/path/to/file%1.2d");
#endif
    ASSERT_EQ(parsed_paths.size(), 2u) << Meta::toStr(parsed_paths);
#if defined(_WIN32)
    EXPECT_EQ(parsed_paths[0].str(), "C:\\path\\to\\file01");
    EXPECT_EQ(parsed_paths[1].str(), "C:\\path\\to\\file02");
#else
    EXPECT_EQ(parsed_paths[0].str(), "/path/to/file01");
    EXPECT_EQ(parsed_paths[1].str(), "/path/to/file02");
#endif
}

TEST(PathArrayTest, ParsePath_StarWithSubdirectories) {
    struct StarMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& parent) const override {
#if defined(_WIN32)
            if (parent == file::Path("C:\\path\\to")) {
                return {
                    file::Path("C:\\path\\to\\file_a.txt"),
                    file::Path("C:\\path\\to\\file_b.log"),
                    file::Path("C:\\path\\to\\another_file.txt"),
                    file::Path("C:\\path\\to\\subdir"),
                    file::Path("C:\\path\\to\\subdir\\file_c.txt") // Not a direct child
                };
            }
#else
            if (parent == file::Path("/path/to")) {
                return {
                    file::Path("/path/to/file_a.txt"),
                    file::Path("/path/to/file_b.log"),
                    file::Path("/path/to/another_file.txt"),
                    file::Path("/path/to/subdir"),
                    file::Path("/path/to/subdir/file_c.txt") // Not a direct child
                };
            }
#endif
            return {};
        }

        bool is_folder(const file::Path& path) const override {
            // Mark the following as folders:
#if defined(_WIN32)
            return path == file::Path("C:\\path\\to") || path == file::Path("C:\\path\\to\\subdir");
#else
            return path == file::Path("/path/to") || path == file::Path("/path/to/subdir");
#endif
        }

        bool exists(const file::Path& path) const override {
            auto parent = path.remove_filename();
            return find_files(parent).count(path) > 0;
        }
    };

#if defined(_WIN32)
    auto parsed_paths = resolve_paths_artificially<StarMockFilesystem>("C:\\path\\to\\*");
    // Expecting file_a.txt, file_b.log, another_file.txt, and subdir (assuming subdir counts as a path too)
    // Note: The behavior for whether directories are returned or not depends on code;
    //       if directories should not match '*', filter them out in a real test scenario.
    //       For this test, we assume directories are matched just like files.
    ASSERT_EQ(parsed_paths.size(), 4);
    EXPECT_EQ(parsed_paths[0].str(), "C:\\path\\to\\another_file.txt");
    EXPECT_EQ(parsed_paths[1].str(), "C:\\path\\to\\file_a.txt");
    EXPECT_EQ(parsed_paths[2].str(), "C:\\path\\to\\file_b.log");
    EXPECT_EQ(parsed_paths[3].str(), "C:\\path\\to\\subdir");
#else
    auto parsed_paths = resolve_paths_artificially<StarMockFilesystem>("/path/to/*");
    ASSERT_EQ(parsed_paths.size(), 4);
    EXPECT_EQ(parsed_paths[0].str(), "/path/to/another_file.txt");
    EXPECT_EQ(parsed_paths[1].str(), "/path/to/file_a.txt");
    EXPECT_EQ(parsed_paths[2].str(), "/path/to/file_b.log");
    EXPECT_EQ(parsed_paths[3].str(), "/path/to/subdir");
    
    const auto array = file::_PathArray<StarMockFilesystem>::from_input("/path/to/*").resolved_at();
    EXPECT_EQ(array.size(), 4u);
    EXPECT_EQ(array.toStr(), Meta::toStr(array.get_paths()));
#endif
}

// Test pattern matching with %10.100.6d
#if defined(_WIN32)
#include <windows.h>
#endif

#include <gtest/gtest.h>
// ... other includes ...

TEST(PathArrayTest, ParsePath_ConsecutiveFiles_10_100) {
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
            // Generate mock files from 10 to 100
            std::set<file::Path> mock_files;
            for (int i = 10; i <= 100; ++i) {
                std::stringstream ss;
                ss << std::setw(6) << std::setfill('0') << i;  // Zero padding to 6 digits
#if defined(_WIN32)
                mock_files.insert(file::Path("C:\\path\\to\\file" + ss.str() + ".mp4"));
#else
                mock_files.insert(file::Path("/path/to/file" + ss.str() + ".mp4"));
#endif
            }
            return mock_files;
        }

        bool is_folder(const file::Path& path) const override {
            if(path == "C:\\path\\to" || path == "/path/to")
                return true;
            if(path == "C:\\path" || path == "/path")
				return true;
            if(path == "C:\\" || path == "/")
                return true;
            return false;
        }

        bool exists(const file::Path& path) const override {
            return find_files(path).count(path) > 0;
        }
    };
     
#if defined(_WIN32)
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("C:\\path\\to\\file%10.100.6d.mp4");
#else
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("/path/to/file%10.100.6d.mp4");
#endif

    EXPECT_EQ(parsed_paths.size(), 91); // 100 - 10 + 1 = 91 files

    for (size_t i = 0; i < parsed_paths.size(); ++i) {
        // Generate the expected file name
        size_t file_number = 10 + i; // Starting from 10
        std::stringstream ss;
        ss << std::setw(6) << std::setfill('0') << file_number;  // Zero padding to 6 digits

#if defined(_WIN32)
        std::string expected_file_name = "C:\\path\\to\\file" + ss.str() + ".mp4";
#else
        std::string expected_file_name = "/path/to/file" + ss.str() + ".mp4";
#endif

        // Compare
        EXPECT_EQ(parsed_paths[i].str(), expected_file_name);
    }
}

// Test pattern matching with %10.3d
TEST(PathArrayTest, ParsePath_From10ToEnd) {
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
#if defined(_WIN32)
            return { file::Path("C:\\path\\to\\file010"), file::Path("C:\\path\\to\\file011") };
#else
            return { file::Path("/path/to/file010"), file::Path("/path/to/file011") };
#endif
        }
        bool is_folder(const file::Path& ) const override {
            return true;
        }
        bool exists(const file::Path& path) const override {
            return find_files(path).count(path) > 0;
        }
    };

#if defined(_WIN32)
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("C:\\path\\to\\file%10.3d");
    ASSERT_EQ(parsed_paths.size(), 2);
    EXPECT_EQ(parsed_paths[0].str(), "C:\\path\\to\\file010");
    EXPECT_EQ(parsed_paths[1].str(), "C:\\path\\to\\file011");
#else
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("/path/to/file%10.3d");
    ASSERT_EQ(parsed_paths.size(), 2);
    EXPECT_EQ(parsed_paths[0].str(), "/path/to/file010");
    EXPECT_EQ(parsed_paths[1].str(), "/path/to/file011");
#endif
}

// Custom mock filesystem for this specific test case
struct RootMockFilesystem : public file::FilesystemInterface {
    std::set<file::Path> find_files(const file::Path& path) const override {
#if defined(_WIN32)
        if (path == file::Path("C:\\")) {
            return { file::Path("C:\\file1.txt"), file::Path("C:\\folder1") };
        }
#else
        if (path == file::Path("/")) {
            return { file::Path("/file1.txt"), file::Path("/folder1") };
        }
#endif
        return {};
    }

    bool is_folder(const file::Path& path) const override {
        return path == file::Path("C:\\") || path == file::Path("/");
    }

    bool exists(const file::Path& path) const override {
        return find_files(path.remove_filename()).contains(path) > 0;
    }
};

TEST(PathArrayTest, RootFolderTest) {
#if defined(_WIN32)
    const auto pa = file::_PathArray<RootMockFilesystem>::from_input("C:\\*");
#else
    const auto pa = file::_PathArray<RootMockFilesystem>::from_input("/*");
#endif
    const auto files = pa.resolved_at();
    const auto& paths = files.get_paths();
    ASSERT_EQ(paths.size(), 2);
#if defined(_WIN32)
    EXPECT_EQ(paths[0].str(), "C:\\file1.txt");
    EXPECT_EQ(paths[1].str(), "C:\\folder1");
#else
    EXPECT_EQ(paths[0].str(), "/file1.txt");
    EXPECT_EQ(paths[1].str(), "/folder1");
#endif
}

// Test pattern matching with %3d
TEST(PathArrayTest, ParsePath_3DigitsPadded) {
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
#if defined(_WIN32)
            return { file::Path("C:\\path\\to\\file000"), file::Path("C:\\path\\to\\file001") };
#else
            return { file::Path("/path/to/file000"), file::Path("/path/to/file001") };
#endif
        }
        bool is_folder(const file::Path& ) const override {
            return true;
        }
        bool exists(const file::Path& path) const override {
            return find_files(path).count(path) > 0;
        }
    };

#if defined(_WIN32)
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("C:\\path\\to\\file%3d");
    ASSERT_EQ(parsed_paths.size(), 2);
    EXPECT_EQ(parsed_paths[0].str(), "C:\\path\\to\\file000");
    EXPECT_EQ(parsed_paths[1].str(), "C:\\path\\to\\file001");
#else
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("/path/to/file%3d");
    ASSERT_EQ(parsed_paths.size(), 2);
    EXPECT_EQ(parsed_paths[0].str(), "/path/to/file000");
    EXPECT_EQ(parsed_paths[1].str(), "/path/to/file001");
#endif
}

// Test pattern matching with %03d (should be the same as %3d)
TEST(PathArrayTest, ParsePath_03DigitsPadded) {
    // Custom mock filesystem for this specific test case
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
#if defined(_WIN32)
            return { file::Path("C:\\path\\to\\file000"), file::Path("C:\\path\\to\\file001") };
#else
            return { file::Path("/path/to/file000"), file::Path("/path/to/file001") };
#endif
        }
        bool is_folder(const file::Path& ) const override {
            return true;
        }
        bool exists(const file::Path& path) const override {
            return find_files(path).count(path) > 0;
        }
    };

#if defined(_WIN32)
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("C:\\path\\to\\file%03d");
    ASSERT_EQ(parsed_paths.size(), 2);
    EXPECT_EQ(parsed_paths[0].str(), "C:\\path\\to\\file000");
    EXPECT_EQ(parsed_paths[1].str(), "C:\\path\\to\\file001");
#else
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("/path/to/file%03d");
    ASSERT_EQ(parsed_paths.size(), 2);
    EXPECT_EQ(parsed_paths[0].str(), "/path/to/file000");
    EXPECT_EQ(parsed_paths[1].str(), "/path/to/file001");
#endif
}

// Test pattern matching with filenames having spaces
TEST(PathArrayTest, ParsePath_FilenamesWithSpaces) {
    // Custom mock filesystem for this specific test case
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
#if defined(_WIN32)
            return { file::Path("C:\\path to\\file 000"), file::Path("C:\\path to\\file 001") };
#else
            return { file::Path("/path to/file 000"), file::Path("/path to/file 001") };
#endif
        }
        bool is_folder(const file::Path& ) const override {
            return true;
        }
        bool exists(const file::Path& path) const override {
            return find_files(path).count(path) > 0;
        }
    };

#if defined(_WIN32)
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("C:\\path to\\file %3d");
    ASSERT_EQ(parsed_paths.size(), 2);
    EXPECT_EQ(parsed_paths[0].str(), "C:\\path to\\file 000");
    EXPECT_EQ(parsed_paths[1].str(), "C:\\path to\\file 001");
#else
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("/path to/file %3d");
    ASSERT_EQ(parsed_paths.size(), 2);
    EXPECT_EQ(parsed_paths[0].str(), "/path to/file 000");
    EXPECT_EQ(parsed_paths[1].str(), "/path to/file 001");
#endif
}

// Test pattern matching with %[10,20,30]
TEST(PathArrayTest, ParsePath_Array) {
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
#if defined(_WIN32)
            return { file::Path("C:\\path\\to\\file010"), file::Path("C:\\path\\to\\file020"), file::Path("C:\\path\\to\\file030") };
#else
            return { file::Path("/path/to/file010"), file::Path("/path/to/file020"), file::Path("/path/to/file030") };
#endif
        }
        bool is_folder(const file::Path& ) const override {
            return true;
        }
        bool exists(const file::Path& path) const override {
            return find_files(path).count(path) > 0;
        }
    };

    // Custom mock filesystem for this specific test case
    LocalMockFilesystem mockFs;

/*#if defined(_WIN32)
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("C:\\path\\to\\file%10.30.3d");
    EXPECT_EQ(parsed_paths[0].str(), "C:\\path\\to\\file010");
    EXPECT_EQ(parsed_paths[1].str(), "C:\\path\\to\\file020");
    EXPECT_EQ(parsed_paths[2].str(), "C:\\path\\to\\file030");
#else
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("/path/to/file%[10,20,30]");
    EXPECT_EQ(parsed_paths[0].str(), "/path/to/file010");
    EXPECT_EQ(parsed_paths[1].str(), "/path/to/file020");
    EXPECT_EQ(parsed_paths[2].str(), "/path/to/file030");
#endif

    EXPECT_EQ(parsed_paths.size(), 3);*/
}

// Test pattern matching with array
TEST(PathArrayTest, ParsePath_ArrayFormat) {
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
            return { file::Path("path/to/file1"), file::Path("/other/path") };
        }

        bool is_folder(const file::Path& ) const override {
            return true;
        }

        bool exists(const file::Path& path) const override {
            return find_files("").count(path) > 0;
        }
    };
    
    auto parsed_paths = file::_PathArray<LocalMockFilesystem>::from_input(R"(["path/to/file1","/other/path"])");
    ASSERT_EQ(parsed_paths.size(), 2);
    
#if defined(_WIN32)
    EXPECT_EQ(parsed_paths[0].str(), R"(path\to\file1)");
    EXPECT_EQ(parsed_paths[1].str(), R"(\other\path)");
#else
    EXPECT_EQ(parsed_paths[0].str(), R"(path/to/file1)");
    EXPECT_EQ(parsed_paths[1].str(), R"(/other/path)");
#endif
}

// Test pattern matching with array
TEST(PathArrayTest, ParsePath_ArrayFormatWindows) {
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
            return { file::Path("path\\to\\file1"), file::Path("C:\\other\\path") };
        }

        bool is_folder(const file::Path& ) const override {
            return true;
        }

        bool exists(const file::Path& path) const override {
            return find_files("").count(path) > 0;
        }
    };
    
    auto parsed_paths = file::_PathArray<LocalMockFilesystem>::from_input(R"(["path\\to\\file1","C:\\other\\path"])");
    ASSERT_EQ(parsed_paths.size(), 2);

#if defined(_WIN32)
    EXPECT_EQ(parsed_paths[0].str(), R"(path\to\file1)");
    EXPECT_EQ(parsed_paths[1].str(), R"(C:\other\path)");
#else
    EXPECT_EQ(parsed_paths[0].str(), R"(path/to/file1)");
    EXPECT_EQ(parsed_paths[1].str(), R"(C:/other/path)");
#endif
}

// Test pattern matching with *
TEST(PathArrayTest, ParsePath_Star) {
    struct LocalMockFilesystem : public file::FilesystemInterface {
        std::set<file::Path> find_files(const file::Path& ) const override {
#if defined(_WIN32)
            return { file::Path("C:\\path\\to\\file1"), file::Path("C:\\path\\to\\file2"), file::Path("C:\\path\\to\\file3") };
#else
            return { file::Path("/path/to/file1"), file::Path("/path/to/file2"), file::Path("/path/to/file3") };
#endif
        }
        bool is_folder(const file::Path& ) const override {
            return true;
        }
        bool exists(const file::Path& path) const override {
            return find_files(path).count(path) > 0;
        }
    };

#if defined(_WIN32)
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("C:\\path\\to\\file*");
    ASSERT_EQ(parsed_paths.size(), 3);
    EXPECT_EQ(parsed_paths[0].str(), "C:\\path\\to\\file1");
    EXPECT_EQ(parsed_paths[1].str(), "C:\\path\\to\\file2");
    EXPECT_EQ(parsed_paths[2].str(), "C:\\path\\to\\file3");
#else
    auto parsed_paths = resolve_paths_artificially<LocalMockFilesystem>("/path/to/file*");
    ASSERT_EQ(parsed_paths.size(), 3);
    EXPECT_EQ(parsed_paths[0].str(), "/path/to/file1");
    EXPECT_EQ(parsed_paths[1].str(), "/path/to/file2");
    EXPECT_EQ(parsed_paths[2].str(), "/path/to/file3");
#endif
}

TEST(FindBasenameTest, EmptyPathArray) {
  file::PathArray emptyArray;
  EXPECT_EQ("", find_basename(emptyArray));
}

TEST(FindBasenameTest, SingleElement) {
  auto singleElement = file::PathArray::from_input( "/path/to/file.txt" );
  EXPECT_EQ("file", find_basename(singleElement));
}

TEST(FindBasenameTest, MultipleElements) {
    auto multipleElements = file::PathArray::from_files({
        "/path/to/file.txt", "/path/to/another_file.txt", "/path/to/yet_another.txt"
    });
  // Replace with your expected result
  EXPECT_EQ("to", find_basename(multipleElements));
}

TEST(FindBasenameTest, MultipleElementsAndSamePrefix) {
    auto multipleElements = file::PathArray::from_files({
        "/path/to/file0001.txt", "/path/to/file0002.txt", "/path/to/file0005.txt"
    });
  // Replace with your expected result
  EXPECT_EQ("to", find_basename(multipleElements));
}

TEST(FindBasenameTest, DifferentDirectories) {
    auto differentDirs = file::PathArray::from_files({
        "/first/path/to/file.txt", "/second/path/to/file.txt"
    });
  // Replace with your expected result
  EXPECT_EQ("file", find_basename(differentDirs));
}

TEST(SanitizeFilenameTest, EmptyString) {
  EXPECT_EQ("", sanitize_filename(""));
}

TEST(SanitizeFilenameTest, NoSpecialChars) {
  EXPECT_EQ("valid_filename.txt", sanitize_filename("valid_filename.txt"));
}

TEST(SanitizeFilenameTest, SpecialChars) {
  EXPECT_EQ("sanitized_filename.txt", sanitize_filename("s/a*n:i?t|i<z>e>d_filename.txt"));
}

TEST(SanitizeFilenameTest, TrailingSpaces) {
  EXPECT_EQ("filename.txt", sanitize_filename("filename.txt  "));
}

TEST(SanitizeFilenameTest, InsideSpaces) {
    EXPECT_EQ("file name.txt", sanitize_filename("file name.txt"));
}

// Test concatenation of two relative paths
TEST(PathConcatenation, RelativeToRelative) {
    Path lhs("path/to");
    Path rhs("relative");
    EXPECT_EQ((lhs / rhs).str(), file::make_path("path","to","relative"));  // Expect paths to be concatenated with separator
}

// Test concatenation where the lhs path has a trailing separator
TEST(PathConcatenation, TrailingSeparator) {
    Path lhs("path/to/");
    Path rhs("relative");
    EXPECT_EQ((lhs / rhs).str(), file::make_path("path","to","relative"));  // Trailing separator should be removed from lhs
}

// Test concatenation where the rhs is an absolute path
TEST(PathConcatenation, AbsoluteRhs) {
    Path lhs("path/to");
    Path rhs("/absolute/path");
    EXPECT_THROW(lhs / rhs, std::invalid_argument);  // Should throw due to absolute rhs
}

// Test concatenation where the lhs is empty
TEST(PathConcatenation, EmptyLhs) {
    Path lhs("");
    Path rhs("relative");
    EXPECT_EQ((lhs / rhs).str(), "relative");
}

// Test concatenation where the rhs is empty
TEST(PathConcatenation, EmptyRhs) {
    Path lhs("path/to");
    Path rhs("");
    EXPECT_EQ((lhs / rhs).str(), lhs.str());  // Empty rhs should result in only lhs
}

// Test concatenation where both paths are empty
TEST(PathConcatenation, BothEmpty) {
    Path lhs("");
    Path rhs("");
    EXPECT_EQ((lhs / rhs).str(), "");
}

// Test concatenation with various special characters in paths
TEST(PathConcatenation, SpecialCharacters) {
    Path lhs("path/with space");
    Path rhs("file@123");
    EXPECT_EQ((lhs / rhs).str(), file::make_path("path","with space", "file@123"));  // Special characters should be handled correctly
}

// Test concatenation with dot and dot-dot segments
/*TEST(PathConcatenation, DotAndDotDot) {
    Path lhs("path/to/.");
    Path rhs("../relative");
    EXPECT_EQ((lhs / rhs).str(), "path/relative");  // Dot and dot-dot should be preserved
}

// Test handling of multiple separators
TEST(PathConcatenation, MultipleSeparators) {
    Path lhs("path//to");
    Path rhs("//relative");
    EXPECT_EQ((lhs / rhs).str(), "path/to/relative");  // Multiple separators should be handled correctly
}*/

// Test handling of multiple separators
TEST(PathConcatenation, AbsoluteToRelative) {
    Path lhs("/path/to");
    Path rhs("relative");
    EXPECT_EQ((lhs / rhs).str(), file::make_path("","path","to","relative"));  // Multiple separators should be handled correctly
}

TEST(ExtensionTests, DotsInPath) {
    Path lhs("/path/to/a.file.with.dots/thatsalso.with.dots");
    EXPECT_EQ(lhs.extension(), "dots");
}

TEST(ExtensionTests, NoDotsInPath) {
    Path lhs("/path/to/afilewithoutdots/thatsalso.with.dots");
    EXPECT_EQ(lhs.extension(), "dots");
}

TEST(ExtensionTests, CommonExtensions) {
    Path lhs1("/path/to/file.txt");
    EXPECT_EQ(lhs1.extension(), "txt");

    Path lhs2("/another/path/image.jpeg");
    EXPECT_EQ(lhs2.extension(), "jpeg");
}

TEST(ExtensionTests, NoExtension) {
    Path lhs("/path/to/afilewithoutextension/");
    EXPECT_EQ(lhs.extension(), "");
}

TEST(ExtensionTests, MultipleDotsInFilename) {
    Path lhs("/path/to.a/file.with.many.dots.ext");
    EXPECT_EQ(lhs.extension(), "ext");
}

/*TEST(ExtensionTests, HiddenFiles) {
    Path lhs("/path/.hiddenfile");
    EXPECT_EQ(lhs.extension(), "");
    
    Path lhs2("/path/to/.another.hidden.ext");
    EXPECT_EQ(lhs2.extension(), "ext");
}*/

TEST(ExtensionTests, DotAtEnd) {
    Path lhs("/path/to/filewithdotatend.");
    EXPECT_EQ(lhs.extension(), "");
}

TEST(ExtensionTests, MultipleExtensions) {
    Path lhs("/path/to/file.tar.gz");
    EXPECT_EQ(lhs.extension(), "gz");
}

TEST(ExtensionTests, NoBasename) {
    Path lhs("/path/to/.ext");
    EXPECT_EQ(lhs.extension(), "ext");
}

TEST(ExtensionTests, UnusualCharactersInExtension) {
    Path lhs("/path/to/file.@#$.weird");
    EXPECT_EQ(lhs.extension(), "weird");
}

TEST(ExtensionTests, EmptyString) {
    Path lhs("");
    EXPECT_EQ(lhs.extension(), "");
}

TEST(ExtensionTests, OnlyDots) {
    Path lhs("....");
    EXPECT_EQ(lhs.extension(), "");
    
    Path lhs2("/path/to/....");
    EXPECT_EQ(lhs2.extension(), "");
}

TEST(ExtensionTests, SpacesInPath) {
    Path lhs("/path/ to /file with spaces.ext");
    EXPECT_EQ(lhs.extension(), "ext");
}

TEST(ExtensionTests, SpecialCharactersInPath) {
    Path lhs("/path/to/file!@#$%^&*().ext");
    EXPECT_EQ(lhs.extension(), "ext");
}

TEST(ExtensionTests, DotsOnlyInPath) {
    Path lhs("/path/to/a.file.without/dots");
    EXPECT_EQ(lhs.extension(), "");
}

// Test the constructor and normalization of path separators
TEST(PathNormalization, SeparatorNormalization) {
    auto s = file::make_path({ "path","to","directory" });
    Path p1(s);
    EXPECT_EQ(p1.str(), s);  // Backslashes should be converted to OS_SEP

    Path p2(s + std::string(1, file::Path::os_sep()));  // Trailing separator
    EXPECT_EQ(p1.str(), s);  // Trailing separator should be removed
}

// Test the constructor with only a root slash
TEST(PathNormalization, RootSlashPreservation) {
    Path root("/");
    EXPECT_EQ(root.str(), "/");  // Single root slash should be preserved
}

// Test concatenation with empty rhs and lhs having a trailing separator
TEST(PathConcatenation, EmptyRhsWithTrailingSeparator) {
    Path lhs("path/to/");
    Path rhs("");
    EXPECT_EQ((lhs / rhs).str(), file::make_path("path","to"));  // Trailing separator should be removed, and only lhs returned
}

// Test concatenation with both paths non-empty
TEST(PathConcatenation, NonEmptyPaths) {
    Path lhs("path/to");
    Path rhs("next/dir");
    EXPECT_EQ((lhs / rhs).str(), file::make_path("path","to", "next", "dir"));  // Paths should be concatenated with separator
}

// Test existence checks with empty paths
TEST(PathExistence, EmptyPathCheck) {
    Path emptyPath("");
    EXPECT_FALSE(emptyPath.exists());  // Empty path should not exist
    EXPECT_FALSE(emptyPath.is_folder());  // Empty path should not be considered a folder
    EXPECT_FALSE(emptyPath.is_regular());  // Empty path should not be considered a regular file
}

// Define a custom mock filesystem for the test cases
struct MockFilesystem : public file::FilesystemInterface {
    std::set<file::Path> find_files(const file::Path& ) const override {
        // Define the mock behavior for finding files
#if defined(_WIN32)
        return { file::Path("C:\\mock\\path1"), file::Path("C:\\mock\\path2") };
#else
        return { file::Path("/mock/path1"), file::Path("/mock/path2") };
#endif
    }
    bool is_folder(const file::Path& ) const override {
        // Define the mock behavior for checking if a path is a folder
        return true;
    }
    bool exists(const file::Path& path) const override {
        // Define the mock behavior for checking if a path exists
        return find_files(path).count(path) > 0;
    }
};

TEST(PathArrayTest, EmptyConstructor) {
    const file::PathArray paths;
    EXPECT_FALSE(paths.expression().has_value());
    EXPECT_TRUE(paths.empty());
}

TEST(PathArrayTest, SinglePvFileMatchesItsExtension) {
    const auto recording = file::PathArray::from_files({"recording.PV"});
    EXPECT_FALSE(recording.empty());
    EXPECT_TRUE(recording.is_single_file());
    EXPECT_TRUE(recording.is_single_file("pv"));
    EXPECT_FALSE(recording.is_single_file("mp4"));
}

TEST(PathArrayTest, EmptyListsHaveNoSourceOrBasename) {
    const auto parsed = file::PathArray::from_input("[]");
    EXPECT_TRUE(parsed.empty());
    EXPECT_TRUE(parsed.get_paths().empty());
    EXPECT_FALSE(parsed.is_single_file());
    EXPECT_FALSE(parsed.all_files_are("pv"));
    EXPECT_TRUE(file::find_basename(parsed).empty());

    const auto from_vector = file::PathArray::from_files({});
    EXPECT_TRUE(from_vector.empty());
    EXPECT_TRUE(file::find_basename(from_vector).empty());

    const auto from_file = file::PathArray::from_file(file::Path{});
    EXPECT_TRUE(from_file.empty());
    EXPECT_FALSE(from_file.has_single_match());
}

TEST(PathArrayTest, AllFilesArePvChecksEveryEntry) {
    const auto recordings = file::PathArray::from_input(R"(["morning.pv","evening.PV"])");
    const auto mixed = file::PathArray::from_input(R"(["morning.pv","evening.mp4"])");
    EXPECT_FALSE(recordings.is_single_file());
    EXPECT_TRUE(recordings.all_files_are("pv"));
    EXPECT_FALSE(mixed.all_files_are("pv"));
}

namespace {
struct RecordingsFilesystem : trex_test::TestFilesystem {
    RecordingsFilesystem() : TestFilesystem{"morning.pv", "evening.pv", "video.mp4"} {}
};
}

TEST(PathArrayTest, PvWildcardChecksAllMatchesOnFirstAccess) {
    const auto recordings = file::_PathArray<RecordingsFilesystem>::from_input("*.pv").resolved_at({});
    EXPECT_TRUE(recordings.all_files_are("pv"));
    EXPECT_FALSE(recordings.has_single_match("pv"));

    const auto missing = file::_PathArray<RecordingsFilesystem>::from_input("missing-*.pv");
    EXPECT_EQ(missing.expression().value_or(""), "missing-*.pv");
    EXPECT_FALSE(missing.empty_or_invalid());
    const auto resolved = missing.resolved_at({});
    EXPECT_TRUE(resolved.empty_or_invalid());
    EXPECT_FALSE(resolved.any_files_are("pv"));
    EXPECT_FALSE(resolved.all_files_are("pv"));
    EXPECT_FALSE(resolved.has_single_match("pv"));
}

TEST(PathArrayTest, AssigningWildcardSettingDoesNotReadTheFilesystem) {
    struct Filesystem : RecordingsFilesystem {
        bool is_folder(const file::Path&) const override {
            throw std::logic_error("Assigning the source setting looked up its directory.");
        }
    };
    using Paths = file::_PathArray<Filesystem>;
    sprite::Property<Paths> source("source");
    const auto wildcard = Paths::from_input("clips/*.mov");

    ASSERT_NO_THROW(source.assign_if(wildcard));
    EXPECT_EQ(source.value(), wildcard);
}

TEST(PathArrayTest, MixedWildcardListChecksFilesFromBothPatterns) {
    const auto movies = file::_PathArray<RecordingsFilesystem>::from_input("*.mp4").resolved_at({});
    const auto pv_files = file::_PathArray<RecordingsFilesystem>::from_input("evening*.pv").resolved_at({});
    auto files = movies.get_paths();
    files.insert(files.end(), pv_files.begin(), pv_files.end());
    const auto recordings = file::PathArray::from_files(std::move(files));
    EXPECT_TRUE(recordings.any_files_are("pv"));
    EXPECT_TRUE(recordings.any_files_are("mp4"));
    EXPECT_FALSE(recordings.all_files_are("pv"));
    EXPECT_EQ(recordings.size(), 2u);
}

namespace {
struct SurveyFilesystem : trex_test::TestFilesystem {
    SurveyFilesystem() : TestFilesystem{"/launch/clips/day01/fish000.pv", "/launch/clips/day01/fish001.pv",
                                        "/launch/clips/day01/notes.txt", "/launch/calibration.tif"} {}
};
}

TEST(PathArrayTest, RelativeWildcardKeepsItsDirectoryWhenExpandedAtLaunch) {
    const auto source = file::_PathArray<SurveyFilesystem>::from_input(R"(clips\day01\fish*.pv)");
    ASSERT_TRUE(source.resolves_to_empty({})) << "The process directory contains no matching recordings.";

    const auto recordings = source.resolved_at("/launch");
    const std::vector<file::Path> expected{"clips/day01/fish000.pv", "clips/day01/fish001.pv"};
    EXPECT_EQ(recordings.get_paths(), expected) << "Only the lookup uses the absolute launch directory.";
}

TEST(PathArrayTest, RelativeNumberedSequenceAndAbsoluteLiteralKeepTheirSpelling) {
    const auto source = file::_PathArray<SurveyFilesystem>::from_input("clips/day01/fish%03d.pv");
    const auto sequence = source.resolved_at("/launch");
    std::vector<file::Path> selected{"/launch/calibration.tif"};
    selected.insert(selected.end(), sequence.begin(), sequence.end());
    const auto files = file::PathArray::from_files(std::move(selected));
    const std::vector<file::Path> expected{"/launch/calibration.tif", "clips/day01/fish000.pv", "clips/day01/fish001.pv"};
    EXPECT_EQ(files.get_paths(), expected);
}

TEST(PathArrayTest, ResolvedFilesKeepPatternCharactersLiteral) {
    const std::vector<file::Path> names{"fish%03d.pv", "a*b.mov"};
    const auto files = file::PathArray::from_files(names);
    EXPECT_FALSE(files.contains_patterns());
    EXPECT_EQ(files.resolve_if("/launch").get_paths(), names);
}

TEST(PathArrayTest, ResolvedPathKeepsPatternCharactersAfterJsonRoundTrip) {
    struct RecordingFilesystem : trex_test::TestFilesystem {
        RecordingFilesystem() : TestFilesystem{"clips/fish%03d.pv", "clips/fish000.pv"} {}
    };
    using Paths = file::_PathArray<RecordingFilesystem>;
    const std::vector<file::Path> selected{"clips/fish%03d.pv"};
    const auto recording = Paths::from_files(selected);

    const auto json = glz::write_json(recording.to_json());
    ASSERT_TRUE(json.has_value());
    const auto restored = Meta::fromStr<Paths>(json.value());

    EXPECT_EQ(restored.get_paths(), selected);
}

TEST(PathArrayTest, ResolvedPathKeepsQuotesAfterJsonRoundTrip) {
    const std::vector<file::Path> selected{"'survey'"};
    const auto original = file::PathArray::from_files(selected);
    const auto json = glz::write_json(original.to_json());
    ASSERT_TRUE(json.has_value());

    const auto restored = Meta::fromStr<file::PathArray>(*json);

    EXPECT_EQ(restored.get_paths(), selected);
}

#ifdef USE_STD_FILESYSTEM
TEST(PathArrayTest, RelativePatternsLookUpTraversalLexically) {
    using Paths = file::_PathArray<SurveyFilesystem>;
    const auto wildcard = Paths::from_input("clips/day01/missing/../fish*.pv");
    const auto numbered = Paths::from_input("clips/day01/missing/../fish%03d.pv");
    const std::vector<file::Path> expected{
        "clips/day01/missing/../fish000.pv",
        "clips/day01/missing/../fish001.pv"
    };

    EXPECT_EQ(wildcard.resolved_at("/launch").get_paths(), expected);
    EXPECT_EQ(numbered.resolved_at("/launch").get_paths(), expected);
}

namespace {
#if defined(_WIN32)
const file::Path relative_test_directory("C:/patharray-test/work");
#else
const file::Path relative_test_directory("/patharray-test/work");
#endif

#if defined(__APPLE__)
const file::Path volume_directory("/Volumes");
#elif defined(__linux__)
const file::Path volume_directory("/mnt");
#endif
}

TEST(PathArrayTest, FilenamesKeepLiteralOrderUnderOneParent) {
    const auto parent = relative_test_directory / "data";
    const auto paths = file::PathArray::from_files({parent / "second%03d.csv", parent / "first.csv"});

    const auto result = paths.filenames();

    ASSERT_TRUE(result.has_value());
    const auto& [base, names] = *result;
    EXPECT_EQ(base, parent);
    EXPECT_EQ(names, file::PathArray::from_files({"second%03d.csv", "first.csv"}));
}

TEST(PathArrayTest, FilenamesRejectDifferentParents) {
    const auto paths = file::PathArray::from_files({
        relative_test_directory / "left/detections.csv",
        relative_test_directory / "right/detections.csv"
    });

    EXPECT_FALSE(paths.filenames().has_value());
}

TEST(PathArrayTest, FilenamesKeepBareNamesWithAnEmptyParent) {
    const auto paths = file::PathArray::from_files({"detections.csv", "detections1.csv"});

    const auto result = paths.filenames();

    ASSERT_TRUE(result.has_value());
    const auto& [base, names] = *result;
    EXPECT_TRUE(base.empty());
    EXPECT_EQ(names, paths);
}

TEST(PathArrayTest, FilenamesPreserveWildcardWithoutMatchingFiles) {
    const auto parent = relative_test_directory / "missing";
    const auto paths = file::PathArray::from_expression((parent / "detections*.csv").str());

    const auto result = paths.filenames();

    ASSERT_TRUE(result.has_value());
    const auto& [base, names] = *result;
    EXPECT_EQ(base, parent);
    EXPECT_EQ(names.expression().value_or(""), "detections*.csv");
}

TEST(PathArrayTest, FilenamesPreserveNumberedExpressionAndRelativeParent) {
    const file::Path parent("../data");
    const auto paths = file::PathArray::from_expression((parent / "detections%03d.csv").str());

    const auto result = paths.filenames();

    ASSERT_TRUE(result.has_value());
    const auto& [base, names] = *result;
    EXPECT_EQ(base, parent);
    EXPECT_EQ(names.expression().value_or(""), "detections%03d.csv");
}

TEST(PathArrayTest, FilenamesRejectEmptyList) {
    const auto paths = file::PathArray::from_files({});

    EXPECT_FALSE(paths.filenames().has_value());
}

TEST(PathArrayTest, LexicallyRelativeKeepsSinglePathAsAnExpression) {
    const auto base = relative_test_directory / "survey";
    const file::Path expected("media/first.mov");
    const auto source = file::PathArray::from_input((base / expected).toStr());

    const auto relative = file::lexically_relative(source, base);

    ASSERT_TRUE(relative.has_value());
    EXPECT_EQ(relative->expression().value_or(""), expected.str());
}

TEST(PathArrayTest, LexicallyRelativePreservesQuotesInFilename) {
    const auto base = relative_test_directory / "survey";
    const auto source = file::PathArray::from_input((base / "'take 1'").toStr());

    const auto relative = file::lexically_relative(source, base);

    ASSERT_TRUE(relative.has_value());
    EXPECT_EQ(relative->expression().value_or(""), "'take 1'");
    EXPECT_EQ(file::PathArray::from_input(relative->toStr()), *relative);
}

TEST(PathArrayTest, LexicallyRelativeKeepsBracketedFilenameAsAnExpression) {
    const auto base = relative_test_directory / "survey";
    const auto source = file::PathArray::from_input((base / "[take]").toStr());

    const auto relative = file::lexically_relative(source, base);

    ASSERT_TRUE(relative.has_value());
    EXPECT_EQ(relative->expression().value_or(""), "[take]");
    EXPECT_EQ(file::PathArray::from_input(relative->toStr()), *relative);
    const auto json = glz::write_json(relative->to_json());
    ASSERT_TRUE(json.has_value());
    EXPECT_EQ(Meta::fromStr<file::PathArray>(*json), *relative);
}

TEST(PathArrayTest, LexicallyRelativePreservesWildcardExpression) {
    const auto base = relative_test_directory / "survey";
    const file::Path expected("media/*.mov");
    const auto source = file::PathArray::from_input((base / expected).toStr());

    const auto relative = file::lexically_relative(source, base);

    ASSERT_TRUE(relative.has_value());
    EXPECT_EQ(relative->expression().value_or(""), expected.str());
}

TEST(PathArrayTest, LexicallyRelativePreservesNumberedExpression) {
    const auto base = relative_test_directory / "survey";
    const file::Path expected("frames/fish%03d.png");
    const auto source = file::PathArray::from_input((base / expected).toStr());

    const auto relative = file::lexically_relative(source, base);

    ASSERT_TRUE(relative.has_value());
    EXPECT_EQ(relative->expression().value_or(""), expected.str());
}

TEST(PathArrayTest, LexicallyRelativePreservesLiteralListOrderAndDuplicates) {
    const auto base = relative_test_directory / "survey";
    const auto source = file::PathArray::from_files({
        base / "media/second.mov",
        base / "frames/fish%03d.png",
        base / "media/first.mov",
        base / "media/second.mov"
    });

    const auto relative = file::lexically_relative(source, base);

    ASSERT_TRUE(relative.has_value());
    ASSERT_FALSE(relative->needs_resolving());
    const std::vector<file::Path> expected{
        "media/second.mov",
        "frames/fish%03d.png",
        "media/first.mov",
        "media/second.mov"
    };
    EXPECT_EQ(relative->get_paths(), expected);
}

TEST(PathArrayTest, LexicallyRelativeCanReferToASiblingDirectory) {
    const auto base = relative_test_directory / "survey";
    const auto source = file::PathArray::from_file(relative_test_directory / "shared/raw.mov");

    const auto relative = file::lexically_relative(source, base);

    ASSERT_TRUE(relative.has_value());
    ASSERT_FALSE(relative->needs_resolving());
    const std::vector<file::Path> expected{"../shared/raw.mov"};
    EXPECT_EQ(relative->get_paths(), expected);
}

TEST(PathArrayTest, LexicallyRelativeRejectsAResultThatResolvesToAnotherFile) {
    const auto base = relative_test_directory / "scratch/../project";
    const auto source = file::PathArray::from_file(relative_test_directory / "scratch/raw.mov");

    EXPECT_FALSE(file::lexically_relative(source, base).has_value());
}

TEST(PathArrayTest, LexicallyRelativeReturnsDotForTheBaseDirectory) {
    const auto base = relative_test_directory / "survey";
    const auto source = file::PathArray::from_file(base);

    const auto relative = file::lexically_relative(source, base);

    ASSERT_TRUE(relative.has_value());
    ASSERT_FALSE(relative->needs_resolving());
    const std::vector<file::Path> expected{"."};
    EXPECT_EQ(relative->get_paths(), expected);
}

TEST(PathArrayTest, LexicallyRelativeRejectsEmptyExpression) {
    const auto base = relative_test_directory / "survey";
    const auto source = file::PathArray::from_expression("");

    const auto relative = file::lexically_relative(source, base);

    EXPECT_FALSE(relative.has_value());
}

TEST(PathArrayTest, LexicallyRelativeRejectsEmptyList) {
    const auto base = relative_test_directory / "survey";
    const auto source = file::PathArray::from_files({});

    const auto relative = file::lexically_relative(source, base);

    EXPECT_FALSE(relative.has_value());
}

TEST(PathArrayTest, LexicallyRelativeRejectsAnEmptyFileInAList) {
    const auto base = relative_test_directory / "survey";
    const file::PathArray source(std::vector<file::Path>{base / "media/first.mov", {}});

    EXPECT_FALSE(file::lexically_relative(source, base, 1).has_value());
}

TEST(PathArrayTest, LexicallyRelativeRejectsRelativeExpressionWithAbsoluteBase) {
    const auto base = relative_test_directory / "survey";
    const auto source = file::PathArray::from_input("media/first.mov");

    const auto relative = file::lexically_relative(source, base);

    EXPECT_FALSE(relative.has_value());
}

TEST(PathArrayTest, LexicallyRelativeRejectsListWithRelativeEntry) {
    const auto base = relative_test_directory / "survey";
    const auto source = file::PathArray::from_files({
        base / "media/first.mov",
        "media/second.mov"
    });

    const auto relative = file::lexically_relative(source, base);

    EXPECT_FALSE(relative.has_value());
}

TEST(PathArrayTest, LexicallyRelativeRejectsRelativeBaseWithAbsoluteInput) {
    const file::Path base("survey");
    const auto source = file::PathArray::from_file(relative_test_directory / "survey/media/first.mov");

    const auto relative = file::lexically_relative(source, base);

    EXPECT_FALSE(relative.has_value());
}

#if defined(__APPLE__) || defined(__linux__)
TEST(PathArrayTest, LexicallyRelativeRejectsDifferentTopLevelDirectoriesOnTheDefaultVolume) {
    const file::Path base("/projects/survey");
    const file::Path movie("/data/raw.mov");

    EXPECT_FALSE(movie.lexically_relative(base).has_value());
}

TEST(PathArrayTest, LexicallyRelativeTreatsTheVolumeDirectoryAndSimilarNamesAsOrdinaryPaths) {
#if defined(__APPLE__)
    const file::Path base("/Volumes-data/project");
    const file::Path movie("/Volumes-data/media/raw.mov");
#else
    const file::Path base("/mnt-data/project");
    const file::Path movie("/mnt-data/media/raw.mov");
#endif

    EXPECT_EQ(volume_directory.lexically_relative("/"), file::Path(volume_directory.filename()));
    EXPECT_EQ(volume_directory.lexically_relative(volume_directory), file::Path("."));
    EXPECT_EQ(movie.lexically_relative(base), file::Path("../media/raw.mov"));
}

/// TEMPORARILY WE WILL ACCEPT THESE SWITCHES
/*TEST(PathArrayTest, LexicallyRelativeRejectsCrossingBetweenFilesystemRootAndExternalVolume) {
    const file::Path root("/");
    const auto volume = volume_directory / "USB";
    const auto movie = volume / "raw.mov";

    EXPECT_FALSE(movie.lexically_relative(root).has_value());
    EXPECT_FALSE(root.lexically_relative(volume).has_value());
}*/

TEST(PathArrayTest, LexicallyRelativeRejectsCrossingBetweenVolumeDirectoryAndExternalVolume) {
    const auto volume = volume_directory / "USB";
    const auto movie = volume / "raw.mov";

    EXPECT_FALSE(movie.lexically_relative(volume_directory).has_value());
    EXPECT_FALSE(volume_directory.lexically_relative(volume).has_value());
}

TEST(PathArrayTest, LexicallyRelativeAllowsPathsWithinAnExternalVolumeFromItsRoot) {
    const auto volume = volume_directory / "USB";
    const auto project = volume / "project";

    EXPECT_EQ(project.lexically_relative(volume), file::Path("project"));
    EXPECT_EQ(volume.lexically_relative(project), file::Path(".."));
}

TEST(PathArrayTest, LexicallyRelativeRejectsCrossingBetweenDefaultAndExternalVolumes) {
    const file::Path project("/projects/survey");
    const auto external = volume_directory / "USB/survey";

    EXPECT_FALSE((external / "raw.mov").lexically_relative(project).has_value());
    EXPECT_FALSE((project / "raw.mov").lexically_relative(external).has_value());
}

TEST(PathArrayTest, LexicallyRelativeRejectsDifferentExternalVolumes) {
    const auto base = volume_directory / "USB/project";
    const auto movie = volume_directory / "Backup/media/raw.mov";

    EXPECT_FALSE(movie.lexically_relative(base).has_value());
}

TEST(PathArrayTest, LexicallyRelativeAllowsSiblingDirectoriesOnOneExternalVolume) {
    const auto base = volume_directory / "USB/project";
    const auto movie = volume_directory / "USB/media/raw.mov";

    EXPECT_EQ(movie.lexically_relative(base), file::Path("../media/raw.mov"));
}

TEST(PathArrayTest, LexicallyRelativeRejectsParentTraversalToAnotherVolume) {
    const auto base = volume_directory / "USB/project";
    const auto movie = volume_directory / "USB/../Backup/raw.mov";

    EXPECT_FALSE(movie.lexically_relative(base).has_value());
}
#endif

#if defined(__APPLE__) || defined(__linux__) || defined(_WIN32)
TEST(PathArrayTest, LexicallyRelativeRejectsTheWholeListWhenOneMovieIsOnAnotherVolume) {
#if defined(_WIN32)
    const file::Path base("C:/project");
    const file::Path other_movie("D:/media/second.mov");
#else
    const auto base = volume_directory / "USB/project";
    const auto other_movie = volume_directory / "Backup/media/second.mov";
#endif
    const auto source = file::PathArray::from_files({base / "first.mov", other_movie});

    EXPECT_FALSE(file::lexically_relative(source, base).has_value());
}
#endif

TEST(PathArrayTest, LexicallyRelativeAllowsDifferentTopLevelDirectoriesOnTheSameDrive) {
    const file::Path base("C:/projects/survey");
    const file::Path movie("c:/data/raw.mov");

    EXPECT_EQ(file::detail::windows_lexically_relative(movie, base), fs::path("../../data/raw.mov"));
}

TEST(PathArrayTest, LexicallyRelativeRejectsDifferentDrives) {
    const file::Path base("C:/patharray-test/work/survey");
    const file::Path source("D:/patharray-test/work/survey/media/first.mov");

    EXPECT_TRUE(file::detail::windows_lexically_relative(source, base).empty());
}

TEST(PathArrayTest, LexicallyRelativePreservesWindowsDriveRoot) {
    const file::Path base("C:/");
    const file::Path source("C:/media/first.mov");

    EXPECT_EQ(file::detail::windows_lexically_relative(source, base), fs::path("media/first.mov"));
    EXPECT_EQ(file::detail::windows_lexically_relative(file::Path("c:/media/first.mov"), base),
              fs::path("media/first.mov"));
    EXPECT_NE(base, file::Path("C:"));
}

TEST(PathArrayTest, LexicallyRelativePreservesWildcardOnTheSameWindowsShare) {
    const file::Path base(R"(\\lab\project\run)");
    const file::Path source("//lab/project/run/media/*.mov");

    EXPECT_EQ(file::detail::windows_lexically_relative(source, base), fs::path("media/*.mov"));
}

TEST(PathArrayTest, LexicallyRelativeRejectsDifferentSharesOnTheSameWindowsServer) {
    const file::Path base("//lab/project/run");
    const file::Path source("//lab/archive/run/media/first.mov");

    EXPECT_TRUE(file::detail::windows_lexically_relative(source, base).empty());
    if constexpr(file::Path::os_sep() == '\\') {
        EXPECT_FALSE(file::lexically_relative(file::PathArray::from_file(source), base).has_value());
    }
}

TEST(PathArrayTest, LexicallyRelativeRejectsSharesOnDifferentWindowsServers) {
    const file::Path base("//lab/project/run");
    const file::Path source("//other/project/run/media/first.mov");

    EXPECT_TRUE(file::detail::windows_lexically_relative(source, base).empty());
}
#endif

// Test parsing and resolving a single path.
TEST(PathArrayTest, SinglePathConstructor) {
    const auto paths = file::_PathArray<MockFilesystem>::from_input("path/to/file").resolve_if();
    ASSERT_EQ(paths.get_paths().size(), 1);  // Expect one path
    EXPECT_EQ(paths.get_paths().front().str(), file::make_path("path", "to", "file"));  // Check the path is correct
}

// Test construction from a vector of literal paths.
TEST(PathArrayTest, VectorOfStringConstructor) {
    std::vector<file::Path> vec_paths = {"path/to/file1", "path/to/file2"};
    auto paths = file::_PathArray<MockFilesystem>::from_files(vec_paths);
    ASSERT_EQ(paths.get_paths().size(), 2);  // Expect two paths
    EXPECT_EQ(paths.get_paths()[0].str(), file::make_path("path","to","file1"));  // Check the first path
    EXPECT_EQ(paths.get_paths()[1].str(), file::make_path("path","to","file2"));  // Check the second path
}

TEST(PathArrayTest, CopyAndMoveConstructors) {
    auto original = file::_PathArray<MockFilesystem>::from_input("path/to/file");
    auto copied = original;
    EXPECT_EQ(copied.resolve_if().get_paths().size(), 1);

    file::_PathArray<MockFilesystem> moved = std::move(original);
    EXPECT_EQ(moved.resolve_if().get_paths().size(), 1);
}


// Define a struct to hold the parameters
struct PathTestParams {
    std::string path;
    std::string expectedStr;
    std::string expectedFilename;
};

// Define PrintTo for PathTestParams
void PrintTo(const PathTestParams& params, std::ostream* os) {
    *os << "PathTestParams{ path: \"" << params.path
        << "\", expectedStr: \"" << params.expectedStr
        << "\", expectedFilename: \"" << params.expectedFilename << "\" }";
}

// Optionally, define PrintTo for the Path class if you want more detailed output
void PrintTo(const Path& p, std::ostream* os) {
    *os << "Path{ str: \"" << p.str() << "\", filename: \"" << p.filename() << "\" }";
}


// Define the test fixture class
class PathTest : public ::testing::TestWithParam<PathTestParams> {
protected:
    // You can set up variables here that will be used in each test
};

// Now, use the TEST_P macro to create your parameterized test cases
TEST_P(PathTest, CorrectlyHandlesSeparators) {
    auto params = GetParam();
    Path p(params.path);
    EXPECT_EQ(p.str(), params.expectedStr);
    EXPECT_EQ(p.filename(), params.expectedFilename);
}

// Instantiate the test cases with the parameters for OS_SEP and NOT_OS_SEP
INSTANTIATE_TEST_SUITE_P(Default, PathTest, ::testing::Values(
  PathTestParams{file::make_path({"path", "to", "file"}),
                 file::make_path({"path", "to", "file"}), "file"},

  PathTestParams{file::make_path({"path", "to", "file"}, UseNotOsSep{}),
                 file::make_path({"path", "to", "file"}), "file"},
  PathTestParams{file::make_path({"path", "to.with.ext", "file"}, UseNotOsSep{}),
                 file::make_path({"path", "to.with.ext", "file"}), "file"},
  PathTestParams{file::make_path({"path", "to.with.ext", "file"}),
                 file::make_path({"path", "to.with.ext", "file"}), "file"},

  PathTestParams{file::make_path({"path", "to", "directory", ""}),
                 file::make_path({"path", "to", "directory"}), "directory"},

  PathTestParams{file::make_path({"path", "to", "directory", ""}, UseNotOsSep{}),
                 file::make_path({"path", "to", "directory"}), "directory"},

  PathTestParams{file::make_path({""}), file::make_path({""}), ""},
  PathTestParams{file::make_path({""}, UseNotOsSep{}), file::make_path({""}), ""},
  PathTestParams{"file", "file", "file"},
  PathTestParams{"", "", ""},
  
  PathTestParams{file::make_path({"path", "to", ""}),
                 file::make_path({"path", "to"}), "to"},

  PathTestParams{file::make_path({"path", "to", ""}, UseNotOsSep{}),
                 file::make_path({"path", "to"}), "to"},

  PathTestParams{file::make_path({"path", "to", ".", "..", "file"}),
                 file::make_path({"path", "to", ".", "..", "file"}), "file"},

  PathTestParams{file::make_path({"path", "to", ".", "..", "file"}, UseNotOsSep{}),
                 file::make_path({"path", "to", ".", "..", "file"}), "file"}
  // Add more test cases as necessary
));

struct MakePathTestParams {
    char separator;
    std::vector<const char*> parts;
    std::string expected;
};

class PathUtilTest : public ::testing::TestWithParam<MakePathTestParams> {
protected:
    // Setup and teardown, if needed
};

TEST_P(PathUtilTest, CorrectlyCreatesPath) {
    auto &params = GetParam();
    auto path = (params.separator == file::Path::os_sep()) ?
        file::make_path(params.parts) :
        file::make_path(params.parts, file::UseNotOsSep());
    
    EXPECT_EQ(path, params.expected);
}

INSTANTIATE_TEST_SUITE_P(
    Default,
    PathUtilTest,
    ::testing::Values(
        // Assuming file::Path::os_sep() returns '/' and file::Path::not_os_sep() returns '\\'
      MakePathTestParams{file::Path::os_sep(), 
        {"home", "user", "documents", "file.txt"}, 
        "home" + std::string(1, file::Path::os_sep()) + "user" + std::string(1, file::Path::os_sep()) + "documents" + std::string(1, file::Path::os_sep()) + "file.txt"},

      MakePathTestParams{file::Path::not_os_sep(), 
        {"home", "user", "documents", "file.txt"}, 
        "home" + std::string(1, file::Path::not_os_sep()) + "user" + std::string(1, file::Path::not_os_sep()) + "documents" + std::string(1, file::Path::not_os_sep()) + "file.txt"},

      MakePathTestParams{file::Path::os_sep(), 
        {"", "", "home", "file.txt"}, 
        std::string(1, file::Path::os_sep()) + "home" + std::string(1, file::Path::os_sep()) + "file.txt"},

      MakePathTestParams{file::Path::not_os_sep(), 
        {"home", "", "", "file.txt"}, 
        "home" + std::string(1, file::Path::not_os_sep()) + "file.txt"},

      MakePathTestParams{file::Path::os_sep(), 
        {"home", "file.txt", "", ""}, 
        "home" + std::string(1, file::Path::os_sep()) + "file.txt"},

      MakePathTestParams{file::Path::os_sep(), 
        {"", "home", "file.txt", "", ""}, 
        std::string(1, file::Path::os_sep()) + "home" + std::string(1, file::Path::os_sep()) + "file.txt"}
    )
);

// Define PrintTo for PathTestParams
void PrintTo(const MakePathTestParams& params, std::ostream* os) {
    *os << "PathTestParams{ path: " << Meta::toStr(params.parts)
        << ", expectedStr: \"" << params.expected<< "\" }";
}

#include "omni_fc.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

#include <nlohmann/json.hpp>

namespace omni {
namespace fc {
namespace {

const char * const kParseErrorMessage =
    "工具调用解析失败，无法执行该工具调用。错误信息：";

std::string trim(const std::string & text) {
    size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return text.substr(begin, end - begin);
}

void append_utf8(std::string & out, uint32_t code_point) {
    if (code_point <= 0x7F) {
        out.push_back(static_cast<char>(code_point));
    } else if (code_point <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
        out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    } else if (code_point <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
        out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
        out.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    }
}

bool decode_entity(const std::string & entity, std::string & out) {
    if (entity == "lt")   { out.push_back('<'); return true; }
    if (entity == "gt")   { out.push_back('>'); return true; }
    if (entity == "amp")  { out.push_back('&'); return true; }
    if (entity == "quot") { out.push_back('"'); return true; }
    if (entity == "apos") { out.push_back('\''); return true; }
    if (entity.size() > 1 && entity[0] == '#') {
        const bool hex = entity.size() > 2 && (entity[1] == 'x' || entity[1] == 'X');
        const std::string digits = entity.substr(hex ? 2 : 1);
        if (digits.empty()) return false;
        char * end = nullptr;
        const unsigned long value = std::strtoul(digits.c_str(), &end, hex ? 16 : 10);
        const bool valid_char = value == 0x9 || value == 0xA || value == 0xD
            || (value >= 0x20 && value <= 0xD7FF) || (value >= 0xE000 && value <= 0xFFFD)
            || (value >= 0x10000 && value <= 0x10FFFF);
        if (end == nullptr || *end != '\0' || !valid_char) {
            return false;
        }
        append_utf8(out, static_cast<uint32_t>(value));
        return true;
    }
    return false;
}

bool is_xml_ws(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

size_t xml_comment_end(const std::string & text, size_t i, std::string * error) {
    const size_t end = text.find("-->", i + 4);
    if (end == std::string::npos) {
        if (error != nullptr) *error = "unterminated XML comment";
        return std::string::npos;
    }
    const size_t dash = text.find("--", i + 4);
    if (dash < end || (end > i + 4 && text[end - 1] == '-')) {
        if (error != nullptr) *error = "'--' is not allowed inside XML comment";
        return std::string::npos;
    }
    return end + 3;
}

size_t match_end_tag(const std::string & text, size_t i, const char * name) {
    const size_t name_len = std::strlen(name);
    if (text.compare(i, 2, "</") != 0 || text.compare(i + 2, name_len, name) != 0) {
        return 0;
    }
    size_t j = i + 2 + name_len;
    while (j < text.size() && is_xml_ws(text[j])) ++j;
    return (j < text.size() && text[j] == '>') ? j + 1 - i : 0;
}

void append_xml_normalized(std::string & out, const std::string & raw, size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
        if (raw[i] == '\r') {
            if (i + 1 < end && raw[i + 1] == '\n') {
                ++i;
            }
            out.push_back('\n');
        } else {
            out.push_back(raw[i]);
        }
    }
}

std::string decode_xml_text(const std::string & raw, std::string * error, bool allow_cdata = true) {
    std::string out;
    out.reserve(raw.size());
    size_t i = 0;
    while (i < raw.size()) {
        if (allow_cdata && raw.compare(i, 9, "<![CDATA[") == 0) {
            const size_t end = raw.find("]]>", i + 9);
            if (end == std::string::npos) {
                if (error != nullptr) *error = "unterminated CDATA section";
                return out;
            }
            append_xml_normalized(out, raw, i + 9, end);
            i = end + 3;
            continue;
        }
        if (allow_cdata && raw.compare(i, 4, "<!--") == 0) {
            const size_t end = xml_comment_end(raw, i, error);
            if (end == std::string::npos) return out;
            i = end;
            continue;
        }
        if (raw[i] == '<') {
            if (error != nullptr) *error = "unescaped '<' in XML text";
            return out;
        }
        if (allow_cdata && raw.compare(i, 3, "]]>") == 0) {
            if (error != nullptr) *error = "']]>' is not allowed in XML text";
            return out;
        }
        if (raw[i] == '&') {
            const size_t end = raw.find(';', i + 1);
            if (end == std::string::npos) {
                if (error != nullptr) *error = "unterminated XML entity";
                return out;
            }
            const std::string entity = raw.substr(i + 1, end - (i + 1));
            if (!decode_entity(entity, out)) {
                if (error != nullptr) *error = "unknown XML entity: &" + entity + ";";
                return out;
            }
            i = end + 1;
            continue;
        }
        if (raw[i] == '\r') {
            if (i + 1 < raw.size() && raw[i + 1] == '\n') {
                ++i;
            }
            out.push_back(allow_cdata ? '\n' : ' ');
            ++i;
            continue;
        }
        const unsigned char ch = static_cast<unsigned char>(raw[i]);
        if (ch < 0x20 && ch != '\t' && ch != '\n') {
            if (error != nullptr) *error = "invalid XML character";
            return out;
        }
        out.push_back(!allow_cdata && (ch == '\t' || ch == '\n') ? ' ' : raw[i]);
        ++i;
    }
    return out;
}

bool skip_xml_ws_and_comments(const std::string & text, size_t & i, std::string * error) {
    while (i < text.size()) {
        while (i < text.size() && is_xml_ws(text[i])) ++i;
        if (text.compare(i, 4, "<!--") == 0) {
            const size_t end = xml_comment_end(text, i, error);
            if (end == std::string::npos) return false;
            i = end;
            continue;
        }
        break;
    }
    return true;
}

size_t find_param_close(const std::string & text, size_t start, size_t & close_len, std::string * error) {
    size_t i = start;
    while (i < text.size()) {
        if (text.compare(i, 9, "<![CDATA[") == 0) {
            const size_t end = text.find("]]>", i + 9);
            if (end == std::string::npos) {
                if (error != nullptr) *error = "unterminated CDATA section";
                return std::string::npos;
            }
            i = end + 3;
            continue;
        }
        if (text.compare(i, 4, "<!--") == 0) {
            const size_t end = xml_comment_end(text, i, error);
            if (end == std::string::npos) return std::string::npos;
            i = end;
            continue;
        }
        close_len = match_end_tag(text, i, "param");
        if (close_len > 0) {
            return i;
        }
        ++i;
    }
    return std::string::npos;
}

std::string xml_tag_name(const std::string & tag) {
    size_t i = 0;
    while (i < tag.size() && !is_xml_ws(tag[i]) && tag[i] != '/' && tag[i] != '>') ++i;
    return tag.substr(0, i);
}

size_t find_tag_end(const std::string & text, size_t start) {
    char quote = '\0';
    for (size_t i = start; i < text.size(); ++i) {
        const char ch = text[i];
        if (quote != '\0') {
            if (ch == quote) quote = '\0';
            continue;
        }
        if (ch == '"' || ch == '\'') {
            quote = ch;
        } else if (ch == '>') {
            return i;
        }
    }
    return std::string::npos;
}

bool parse_attributes(const std::string & tag, std::map<std::string, std::string> & attrs,
                      std::string * error) {
    size_t i = 0;
    while (i < tag.size() && !is_xml_ws(tag[i]) && tag[i] != '/') {
        ++i;  // skip tag name
    }
    while (i < tag.size()) {
        while (i < tag.size() && is_xml_ws(tag[i])) ++i;
        if (i >= tag.size()) break;
        if (tag[i] == '/') {
            ++i;
            if (i < tag.size()) {
                if (error != nullptr) *error = "unexpected content after '/' in tag";
                return false;
            }
            break;  // self-closing
        }

        const size_t key_start = i;
        while (i < tag.size() && tag[i] != '=' && !is_xml_ws(tag[i])) {
            ++i;
        }
        if (i == key_start) {
            if (error != nullptr) *error = "empty attribute name";
            return false;
        }
        const std::string key = tag.substr(key_start, i - key_start);
        while (i < tag.size() && is_xml_ws(tag[i])) ++i;
        if (i >= tag.size() || tag[i] != '=') {
            if (error != nullptr) *error = "attribute '" + key + "' is missing '='";
            return false;
        }
        ++i;
        while (i < tag.size() && is_xml_ws(tag[i])) ++i;
        if (i >= tag.size() || (tag[i] != '"' && tag[i] != '\'')) {
            if (error != nullptr) *error = "attribute '" + key + "' value must be quoted";
            return false;
        }
        const char quote = tag[i++];
        const size_t value_start = i;
        while (i < tag.size() && tag[i] != quote) ++i;
        if (i >= tag.size()) {
            if (error != nullptr) *error = "unterminated attribute value for '" + key + "'";
            return false;
        }
        if (attrs.count(key) > 0) {
            if (error != nullptr) *error = "duplicate attribute '" + key + "'";
            return false;
        }
        std::string value_error;
        attrs[key] = decode_xml_text(tag.substr(value_start, i - value_start), &value_error,
                                     /*allow_cdata*/ false);
        if (!value_error.empty()) {
            if (error != nullptr) *error = value_error;
            return false;
        }
        ++i;
        if (i < tag.size() && !is_xml_ws(tag[i]) && tag[i] != '/') {
            if (error != nullptr) *error = "attributes must be separated by whitespace";
            return false;
        }
    }
    return true;
}

std::string json_escape(const std::string & text) {
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    for (unsigned char ch : text) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", ch);
                    out += buffer;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
        }
    }
    out.push_back('"');
    return out;
}

using ojson = nlohmann::ordered_json;

bool is_known_type_name(const std::string & name) {
    return name == "string" || name == "boolean" || name == "integer" || name == "number"
        || name == "array" || name == "object" || name == "null";
}

std::string replace_all(std::string text, const std::string & from, const std::string & to) {
    for (size_t pos = text.find(from); pos != std::string::npos; pos = text.find(from, pos + to.size())) {
        text.replace(pos, from.size(), to);
    }
    return text;
}

const ojson * resolve_local_ref(const ojson & root, const ojson & ref, std::string & error) {
    if (!ref.is_string()) {
        error = "$ref must be a string";
        return nullptr;
    }
    const std::string pointer = ref.get<std::string>();
    if (pointer.compare(0, 2, "#/") != 0) {
        error = "$ref only supports local JSON Pointer: " + pointer;
        return nullptr;
    }
    const ojson * node = &root;
    size_t begin = 2;
    while (true) {
        const size_t slash = pointer.find('/', begin);
        const std::string raw = pointer.substr(begin, slash == std::string::npos ? std::string::npos : slash - begin);
        const std::string part = replace_all(replace_all(raw, "~1", "/"), "~0", "~");
        if (!node->is_object() || !node->contains(part)) {
            error = "cannot resolve $ref " + pointer;
            return nullptr;
        }
        node = &node->at(part);
        if (slash == std::string::npos) break;
        begin = slash + 1;
    }
    if (!node->is_object()) {
        error = "$ref " + pointer + " does not point to a schema object";
        return nullptr;
    }
    return node;
}

bool schema_types(const ojson & schema, std::vector<std::string> & types) {
    types.clear();
    const ojson & type = schema.at("type");
    if (type.is_string()) {
        types.push_back(type.get<std::string>());
        return true;
    }
    if (!type.is_array()) return false;
    for (const auto & item : type) {
        if (!item.is_string()) return false;
        types.push_back(item.get<std::string>());
    }
    return true;
}

bool next_code_point(const std::string & text, size_t & i, uint32_t & cp) {
    const unsigned char lead = static_cast<unsigned char>(text[i]);
    size_t len = 1;
    if (lead < 0x80) {
        cp = lead;
    } else if ((lead & 0xE0) == 0xC0) {
        cp = lead & 0x1F; len = 2;
    } else if ((lead & 0xF0) == 0xE0) {
        cp = lead & 0x0F; len = 3;
    } else if ((lead & 0xF8) == 0xF0) {
        cp = lead & 0x07; len = 4;
    } else {
        return false;
    }
    if (i + len > text.size()) return false;
    for (size_t k = 1; k < len; ++k) {
        const unsigned char ch = static_cast<unsigned char>(text[i + k]);
        if ((ch & 0xC0) != 0x80) return false;
        cp = (cp << 6) | (ch & 0x3F);
    }
    i += len;
    return true;
}

bool is_python_space(uint32_t cp) {
    return (cp >= 0x9 && cp <= 0xD) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0
        || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029
        || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

int python_decimal_value(uint32_t cp) {
    static const uint32_t kZeros[] = {
        0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
        0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
        0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0,
        0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0,
        0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x16a60, 0x16b50,
        0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e950, 0x1fbf0,
    };
    for (uint32_t zero : kZeros) {
        if (cp >= zero && cp < zero + 10) return static_cast<int>(cp - zero);
    }
    return -1;
}

bool cast_python_int(const std::string & text, std::string & json) {
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < text.size();) {
        uint32_t cp = 0;
        if (!next_code_point(text, i, cp)) return false;
        cps.push_back(cp);
    }
    size_t begin = 0;
    size_t end = cps.size();
    while (begin < end && is_python_space(cps[begin])) ++begin;
    while (end > begin && is_python_space(cps[end - 1])) --end;
    bool negative = false;
    if (begin < end && (cps[begin] == '+' || cps[begin] == '-')) {
        negative = cps[begin] == '-';
        ++begin;
    }
    std::string digits;
    for (size_t i = begin; i < end; ++i) {
        if (cps[i] == '_' && i > begin && i + 1 < end && cps[i - 1] != '_') continue;
        const int value = python_decimal_value(cps[i]);
        if (value < 0) return false;
        digits.push_back(static_cast<char>('0' + value));
    }
    if (digits.empty() || digits.size() > 4300) return false;
    size_t zeros = 0;
    while (zeros + 1 < digits.size() && digits[zeros] == '0') ++zeros;
    const std::string magnitude = digits.substr(zeros);
    json = (negative && magnitude != "0") ? "-" + magnitude : magnitude;
    return true;
}

bool parse_json_text(const std::string & text, ojson & value, std::string & json) {
    value = ojson::parse(text, nullptr, false);
    if (value.is_discarded()) return false;
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && is_xml_ws(text[begin])) ++begin;
    while (end > begin && is_xml_ws(text[end - 1])) --end;
    json = text.substr(begin, end - begin);
    return true;
}

bool cast_single_type(const std::string & text, const std::string & type, std::string & json,
                      std::string & error) {
    if (type == "null") {
        if (text == "null") { json = "null"; return true; }
        error = "expected null";
        return false;
    }
    if (type == "string") {
        json = json_escape(text);
        return true;
    }
    if (type == "boolean") {
        if (text == "true" || text == "false") { json = text; return true; }
        error = "boolean must be exactly 'true' or 'false'";
        return false;
    }
    if (type == "integer") {
        if (cast_python_int(text, json)) return true;
        error = "invalid integer";
        return false;
    }
    if (type == "number" || type == "array" || type == "object") {
        ojson value;
        if (!parse_json_text(text, value, json)) {
            error = type + " is not valid JSON";
            return false;
        }
        const bool match = type == "number" ? value.is_number()
                         : type == "array"  ? value.is_array()
                                            : value.is_object();
        if (!match) {
            error = "valid JSON but not " + type;
            return false;
        }
        return true;
    }
    error = "invalid JSON Schema type: " + type;
    return false;
}

bool cast_by_schema(const std::string & text, bool is_none, const ojson & schema, const ojson & root,
                    std::vector<std::string> & seen_refs, std::string & json, std::string & error) {
    if (!schema.is_object()) {
        error = "schema is not an object";
        return false;
    }
    if (schema.contains("$ref")) {
        const ojson & ref = schema.at("$ref");
        if (ref.is_string() && std::find(seen_refs.begin(), seen_refs.end(), ref.get<std::string>()) != seen_refs.end()) {
            error = "cyclic $ref: " + ref.get<std::string>();
            return false;
        }
        const ojson * resolved = resolve_local_ref(root, ref, error);
        if (resolved == nullptr) return false;
        if (ref.is_string()) seen_refs.push_back(ref.get<std::string>());
        const bool ok = cast_by_schema(text, is_none, *resolved, root, seen_refs, json, error);
        if (ref.is_string()) seen_refs.pop_back();
        return ok;
    }

    if (schema.contains("anyOf") || schema.contains("oneOf")) {
        // Python: schema.get("anyOf") or schema.get("oneOf") or []
        auto truthy = [&](const char * key) {
            return schema.contains(key) && !schema.at(key).is_null() && !schema.at(key).empty()
                && !(schema.at(key).is_boolean() && !schema.at(key).get<bool>());
        };
        const char * key = truthy("anyOf") ? "anyOf" : truthy("oneOf") ? "oneOf" : nullptr;
        std::string last_error = "no branch";
        if (key != nullptr && schema.at(key).is_array()) {
            for (const auto & sub : schema.at(key)) {
                std::string branch_error;
                if (cast_by_schema(text, is_none, sub, root, seen_refs, json, branch_error)) return true;
                last_error = branch_error;
            }
        }
        error = "all anyOf/oneOf branches failed; last error: " + last_error;
        return false;
    }

    if (!schema.contains("type") || schema.at("type").is_null()) {
        error = "schema has no type";
        return false;
    }
    std::vector<std::string> types;
    if (!schema_types(schema, types)) {
        error = "invalid schema type";
        return false;
    }
    auto has = [&](const char * name) { return std::find(types.begin(), types.end(), name) != types.end(); };

    if (is_none) {
        if (has("null"))   { json = "null"; return true; }
        if (has("string")) { json = "\"\""; return true; }
        error = "empty element but type allows neither null nor string";
        return false;
    }
    if (text == "null" && has("null")) {
        json = "null";
        return true;
    }
    std::string last_error;
    for (const std::string & type : types) {
        if (cast_single_type(text, type, json, last_error)) return true;
    }
    error = "cannot cast to any allowed type; last error: " + last_error;
    return false;
}

bool check_enum_const(const std::string & json, const ojson & schema, const ojson & root, std::string & error) {
    const nlohmann::json value = nlohmann::json::parse(json, nullptr, false);
    std::vector<std::string> seen;
    const ojson * node = &schema;
    while (node != nullptr && node->is_object()) {
        if (node->contains("enum") && node->at("enum").is_array()) {
            bool found = false;
            for (const auto & item : node->at("enum")) {
                if (nlohmann::json::parse(item.dump()) == value) { found = true; break; }
            }
            if (!found) {
                error = json + " is not one of " + node->at("enum").dump();
                return false;
            }
        }
        if (node->contains("const") && nlohmann::json::parse(node->at("const").dump()) != value) {
            error = json + " was expected to be " + node->at("const").dump();
            return false;
        }
        if (!node->contains("$ref") || !node->at("$ref").is_string()) break;
        const std::string ref = node->at("$ref").get<std::string>();
        if (std::find(seen.begin(), seen.end(), ref) != seen.end()) break;
        seen.push_back(ref);
        std::string ignored;
        node = resolve_local_ref(root, node->at("$ref"), ignored);
    }
    return true;
}

const FcToolSchema * select_schema(const FcToolSchemas & schemas, const std::string & wire) {
    if (schemas.empty()) return nullptr;
    std::string target;
    bool found = false;
    for (size_t pos = wire.find("name=\""); pos != std::string::npos && !found; pos = wire.find("name=\"", pos + 1)) {
        const size_t end = wire.find('"', pos + 6);
        if (end == std::string::npos) break;
        if (end > pos + 6) {
            target = wire.substr(pos + 6, end - pos - 6);
            found = true;
        }
    }
    for (size_t pos = wire.find("\"name\""); pos != std::string::npos && !found; pos = wire.find("\"name\"", pos + 1)) {
        size_t i = pos + 6;
        while (i < wire.size() && std::isspace(static_cast<unsigned char>(wire[i]))) ++i;
        if (i >= wire.size() || wire[i] != ':') continue;
        ++i;
        while (i < wire.size() && std::isspace(static_cast<unsigned char>(wire[i]))) ++i;
        if (i >= wire.size() || wire[i] != '"') continue;
        const size_t end = wire.find('"', i + 1);
        if (end != std::string::npos && end > i + 1) {
            target = wire.substr(i + 1, end - i - 1);
            found = true;
        }
    }
    if (found) {
        for (const FcToolSchema & schema : schemas) {
            if (schema.name == target) return &schema;
        }
    }
    return &schemas.front();
}

const char * param_type_name(FcParamType type) {
    switch (type) {
        case FcParamType::Boolean: return "boolean";
        case FcParamType::Integer: return "integer";
        case FcParamType::Number:  return "number";
        case FcParamType::Array:   return "array";
        case FcParamType::Object:  return "object";
        case FcParamType::Null:    return "null";
        case FcParamType::String:
        case FcParamType::Any:     return "string";
    }
    return "string";
}

ojson schema_parameters(const FcToolSchema & schema) {
    if (!schema.parameters_json.empty()) {
        const ojson parsed = ojson::parse(schema.parameters_json, nullptr, false);
        if (!parsed.is_discarded()) return parsed;
    }
    ojson parameters = {{"type", "object"}, {"properties", ojson::object()}};
    for (const auto & [name, type] : schema.params) {
        parameters["properties"][name] = {{"type", param_type_name(type)}};
    }
    if (!schema.required.empty()) parameters["required"] = schema.required;
    return parameters;
}

}  // namespace

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

bool fc_encode_ordinary_text(const TokenIdTable & ids, const FcTokenizeFn & tokenize,
                             const std::string & text, std::vector<int32_t> & out,
                             std::string & error) {
    out.clear();
    error.clear();
    if (text.empty()) {
        return true;
    }
    if (!tokenize) {
        error = "tokenize function is not set";
        return false;
    }

    static const Sym kUserDefined[] = {
        Sym::ThinkStart, Sym::ThinkEnd, Sym::ToolCallStart, Sym::ToolCallEnd,
        Sym::ToolResponseStart, Sym::ToolResponseEnd,
    };
    std::vector<size_t> cuts;
    for (Sym symbol : kUserDefined) {
        const std::string literal = token_literal(symbol);
        for (size_t pos = text.find(literal); pos != std::string::npos;
             pos = text.find(literal, pos + 1)) {
            cuts.push_back(pos + literal.size() - 1);
        }
    }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

    size_t begin = 0;
    std::vector<int32_t> piece_ids;
    auto encode_piece = [&](size_t end) {
        if (end <= begin) return true;
        piece_ids.clear();
        if (!tokenize(text.substr(begin, end - begin), piece_ids)) {
            error = "tokenize failed";
            return false;
        }
        out.insert(out.end(), piece_ids.begin(), piece_ids.end());
        begin = end;
        return true;
    };
    for (size_t cut : cuts) {
        if (!encode_piece(cut)) return false;
    }
    if (!encode_piece(text.size())) return false;

    for (int32_t id : out) {
        const Sym symbol = symbol_of(ids, id);
        if (is_token(symbol)) {
            error = std::string("ordinary text encoded into protocol token ") + symbol_name(symbol)
                  + "; tokenize must use parse_special=false";
            return false;
        }
    }
    return true;
}

bool fc_encode_input_events(const TokenIdTable & ids, const FcTokenizeFn & tokenize,
                            const std::vector<FcEvent> & events,
                            std::vector<int32_t> & out) {
    std::string ignored;
    return fc_encode_input_events(ids, tokenize, events, out, ignored);
}

bool fc_encode_input_events(const TokenIdTable & ids, const FcTokenizeFn & tokenize,
                            const std::vector<FcEvent> & events,
                            std::vector<int32_t> & out, std::string & error) {
    out.clear();
    error.clear();
    if (events.empty()) {
        return true;
    }

    auto fail = [&](const std::string & message) {
        error = message;
        return false;
    };
    auto push_token = [&](Sym symbol) {
        const int32_t id = token_id(ids, symbol);
        if (id < 0) {
            return fail(std::string("unresolved token: ") + symbol_name(symbol));
        }
        out.push_back(id);
        return true;
    };
    auto push_text = [&](const std::string & text, const char * what) {
        std::vector<int32_t> encoded;
        std::string text_error;
        if (!fc_encode_ordinary_text(ids, tokenize, text, encoded, text_error)) {
            return fail(std::string("failed to encode ") + what + ": " + text_error);
        }
        out.insert(out.end(), encoded.begin(), encoded.end());
        return true;
    };

    if (!push_token(Sym::InputEventSlotStart)) return false;
    for (const FcEvent & event : events) {
        if (event.type == FcEventType::StandaloneEvent) {
            if (!push_token(Sym::StandaloneEventStart)) return false;
            if (!push_text(event.content, "standalone_event content")) return false;
            if (!push_token(Sym::StandaloneEventEnd)) return false;
            continue;
        }

        if (event.call_id.empty()) {
            return fail("tool event missing call_id/tool_call_id");
        }
        if (!push_token(Sym::ToolResponseEventStart)) return false;
        if (!push_token(Sym::ToolCallIdStart)) return false;
        if (!push_text(event.call_id, "tool_call_id")) return false;
        if (!push_token(Sym::ToolCallIdEnd)) return false;

        if (event.type == FcEventType::ToolStarted) {
            if (!push_token(Sym::ToolStarted)) return false;
            if (!push_token(Sym::ToolResponseEventEnd)) return false;
            continue;
        }

        if (!push_token(Sym::ToolResponseStart)) return false;
        if (!push_text(event.content, "tool response content")) {
            return false;
        }
        if (!push_token(Sym::ToolResponseEnd)) return false;
        if (!push_token(Sym::ToolResponseEventEnd)) return false;
    }
    return push_token(Sym::InputEventSlotEnd);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

namespace {

const char * const kToolPreamble =
    "You are provided with function signatures within <tools></tools> XML tags:\n";
const char * const kToolGuidelines =
    "\nTool usage guidelines:\n"
    "- You may call zero or more functions. If no function calls are needed, "
    "just answer normally and do not include any <function ... </function>.\n"
    "- When calling a function, return an XML object within <function ... </function> using:\n"
    "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
    "- param-value may be multi-line. If it contains <, & or newline characters, "
    "wrap it in a CDATA block: "
    "<param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

FcParamType param_type_from_schema(const nlohmann::ordered_json & schema) {
    if (!schema.is_object() || !schema.contains("type")) {
        return FcParamType::Any;
    }
    const auto & type = schema.at("type");
    std::string name;
    if (type.is_string()) {
        name = type.get<std::string>();
    } else if (type.is_array()) {
        for (const auto & item : type) {
            if (!item.is_string()) continue;
            const std::string candidate = item.get<std::string>();
            if (candidate != "null") { name = candidate; break; }
        }
    }
    if (name == "string")  return FcParamType::String;
    if (name == "boolean") return FcParamType::Boolean;
    if (name == "integer") return FcParamType::Integer;
    if (name == "number")  return FcParamType::Number;
    if (name == "array")   return FcParamType::Array;
    if (name == "object")  return FcParamType::Object;
    if (name == "null")    return FcParamType::Null;
    return FcParamType::Any;
}

void dump_python_json(const nlohmann::ordered_json & value, std::string & out) {
    if (value.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += nlohmann::ordered_json(it.key()).dump(-1, ' ', /*ensure_ascii*/ false);
            out += ": ";
            dump_python_json(it.value(), out);
        }
        out.push_back('}');
        return;
    }
    if (value.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const auto & item : value) {
            if (!first) out += ", ";
            first = false;
            dump_python_json(item, out);
        }
        out.push_back(']');
        return;
    }
    out += value.dump(-1, ' ', /*ensure_ascii*/ false);
}

bool check_schema_type(const ojson & node, const ojson & root, const std::string & path,
                       std::vector<std::string> & seen_refs, std::string & error) {
    const std::string where = path.empty() ? "/" : path;
    if (!node.is_object()) {
        error = "schema node '" + where + "' is not an object";
        return false;
    }
    if (node.contains("$ref")) {
        const ojson & ref = node.at("$ref");
        if (ref.is_string() && std::find(seen_refs.begin(), seen_refs.end(), ref.get<std::string>()) != seen_refs.end()) {
            error = "schema node '" + where + "' has cyclic $ref: " + ref.get<std::string>();
            return false;
        }
        std::string ref_error;
        const ojson * resolved = resolve_local_ref(root, ref, ref_error);
        if (resolved == nullptr) {
            error = "schema node '" + where + "': " + ref_error;
            return false;
        }
        if (ref.is_string()) seen_refs.push_back(ref.get<std::string>());
        const bool ok = check_schema_type(*resolved, root, path, seen_refs, error);
        if (ref.is_string()) seen_refs.pop_back();
        return ok;
    }

    const bool has_type = node.contains("type");
    if (!has_type && !node.contains("anyOf") && !node.contains("oneOf")) {
        error = "schema node '" + where + "' must declare a type (or anyOf/oneOf)";
        return false;
    }
    for (const char * key : {"anyOf", "oneOf"}) {
        if (!node.contains(key)) continue;
        const ojson & subs = node.at(key);
        if (!subs.is_array() || subs.empty()) {
            error = "'" + path + "/" + key + "' must be a non-empty list";
            return false;
        }
        for (size_t i = 0; i < subs.size(); ++i) {
            if (!check_schema_type(subs[i], root, path + "/" + key + "/" + std::to_string(i), seen_refs, error)) {
                return false;
            }
        }
    }
    if (!has_type) return true;

    std::vector<std::string> types;
    if (!schema_types(node, types) || types.empty()) {
        error = "schema node '" + where + "' type must be a string or a non-empty list of strings";
        return false;
    }
    for (const std::string & type : types) {
        if (!is_known_type_name(type)) {
            error = "schema node '" + where + "' has unsupported type '" + type + "'";
            return false;
        }
    }
    if (std::find(types.begin(), types.end(), "object") != types.end() && node.contains("properties")) {
        const ojson & properties = node.at("properties");
        if (!properties.is_object()) {
            error = "'" + path + "/properties' must be an object";
            return false;
        }
        for (auto it = properties.begin(); it != properties.end(); ++it) {
            if (!check_schema_type(it.value(), root, path + "/properties/" + it.key(), seen_refs, error)) {
                return false;
            }
        }
    }
    if (std::find(types.begin(), types.end(), "array") != types.end() && node.contains("items")
        && !node.at("items").is_null()) {
        const ojson & items = node.at("items");
        if (items.is_array()) {
            for (size_t i = 0; i < items.size(); ++i) {
                if (!check_schema_type(items[i], root, path + "/items/" + std::to_string(i), seen_refs, error)) {
                    return false;
                }
            }
        } else if (!check_schema_type(items, root, path + "/items", seen_refs, error)) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool fc_parse_tool_schemas(const std::string & tools_json, FcToolSchemas & out,
                           std::string & error) {
    out.clear();
    error.clear();
    if (trim(tools_json).empty() || trim(tools_json) == "null") {
        return true;
    }

    const nlohmann::ordered_json parsed =
        nlohmann::ordered_json::parse(tools_json, nullptr, false);
    if (parsed.is_discarded()) {
        error = "system.tools is not valid JSON";
        return false;
    }
    if (!parsed.is_array()) {
        error = "system.tools must be a JSON array";
        return false;
    }

    for (const auto & item : parsed) {
        if (!item.is_object() || !item.contains("function") ||
            !item.at("function").is_object()) {
            error = "each tool must be an object with a function object";
            out.clear();
            return false;
        }
        const auto & fn = item.at("function");
        if (!fn.contains("name") || !fn.at("name").is_string() ||
            fn.at("name").get<std::string>().empty()) {
            error = "tool function.name must be a non-empty string";
            out.clear();
            return false;
        }

        FcToolSchema schema;
        schema.name = fn.at("name").get<std::string>();
        if (fn.contains("parameters") && !fn.at("parameters").is_null()) {
            const auto & parameters = fn.at("parameters");
            if (!parameters.is_object()) {
                error = "tool '" + schema.name + "' parameters must be an object";
                out.clear();
                return false;
            }
            if (parameters.contains("type") &&
                parameters.at("type") != "object") {
                error = "tool '" + schema.name + "' parameters.type must be 'object'";
                out.clear();
                return false;
            }
            std::vector<std::string> seen_refs;
            std::string walk_error;
            if (!parameters.empty() && !check_schema_type(parameters, parameters, "", seen_refs, walk_error)) {
                error = "tool '" + schema.name + "' " + walk_error;
                out.clear();
                return false;
            }
            if (parameters.contains("properties")) {
                const auto & properties = parameters.at("properties");
                if (!properties.is_object()) {
                    error = "tool '" + schema.name + "' parameters.properties must be an object";
                    out.clear();
                    return false;
                }
                for (auto it = properties.begin(); it != properties.end(); ++it) {
                    schema.params[it.key()] = param_type_from_schema(it.value());
                }
            }
            schema.parameters_json = parameters.dump();
            if (parameters.contains("required")) {
                const auto & required = parameters.at("required");
                if (!required.is_array()) {
                    error = "tool '" + schema.name + "' parameters.required must be an array";
                    out.clear();
                    return false;
                }
                for (const auto & name : required) {
                    if (!name.is_string()) {
                        error = "tool '" + schema.name + "' parameters.required must contain strings";
                        out.clear();
                        return false;
                    }
                    schema.required.push_back(name.get<std::string>());
                }
            }
        }
        out.push_back(std::move(schema));
    }
    return true;
}

std::string fc_render_tool_system_block(const std::string & tools_json,
                                        std::string & error) {
    error.clear();
    FcToolSchemas schemas;
    if (!fc_parse_tool_schemas(tools_json, schemas, error)) {
        return "";
    }
    if (schemas.empty()) {
        return "";
    }

    const nlohmann::ordered_json parsed =
        nlohmann::ordered_json::parse(tools_json, nullptr, false);
    std::string definitions;
    dump_python_json(parsed, definitions);

    std::string block;
    block.reserve(definitions.size() + 1024);
    block += kToolPreamble;
    block += "<tools>\n";
    block += definitions;
    block += "\n</tools>\n";
    block += kToolGuidelines;
    return block;
}

// ---------------------------------------------------------------------------
//
//
//   <function name="NAME">
//     <param name="P1">body</param>
//     <param name="P2"/>
//     ...
//   </function>
//
//
//
// ---------------------------------------------------------------------------

FcToolCall fc_parse_tool_call(const std::string & wire, const FcToolSchemas * schemas) {
    FcToolCall call;
    call.wire = wire;
    const std::string & text = wire;

    size_t i = 0;
    std::string xml_error;
    if (!skip_xml_ws_and_comments(text, i, &xml_error)) {
        call.error = "invalid tool call XML: " + xml_error;
        return call;
    }
    if (i >= text.size() || text[i] != '<') {
        call.error = "tool call is not XML";
        return call;
    }

    const size_t open_end = find_tag_end(text, i);
    if (open_end == std::string::npos) {
        call.error = "unterminated <function> tag";
        return call;
    }
    const std::string open_tag = text.substr(i + 1, open_end - i - 1);
    if (xml_tag_name(open_tag) != "function") {
        call.error = "root tag must be <function>";
        return call;
    }

    std::map<std::string, std::string> attrs;
    std::string attr_error;
    if (!parse_attributes(open_tag, attrs, &attr_error)) {
        call.error = "invalid <function> attributes: " + attr_error;
        return call;
    }
    const auto name_it = attrs.find("name");
    if (name_it == attrs.end() || name_it->second.empty()) {
        call.error = "<function> missing name attribute";
        return call;
    }
    call.name = name_it->second;

    const FcToolSchema * schema = nullptr;
    ojson parameters;
    if (schemas != nullptr) {
        schema = select_schema(*schemas, wire);
        if (schema == nullptr || schema->name != call.name) {
            call.error = "no tool definition matched function name: " + call.name;
            return call;
        }
        parameters = schema_parameters(*schema);
    }

    i = open_end + 1;
    bool closed = !open_tag.empty() && open_tag.back() == '/';
    while (!closed) {
        if (i >= text.size()) {
            call.error = "missing </function>";
            return call;
        }
        if (text.compare(i, 4, "<!--") == 0) {
            i = xml_comment_end(text, i, &xml_error);
            if (i == std::string::npos) {
                call.error = "invalid tool call XML: " + xml_error;
                return call;
            }
            continue;
        }
        if (text.compare(i, 9, "<![CDATA[") == 0) {
            const size_t end = text.find("]]>", i + 9);
            if (end == std::string::npos) {
                call.error = "unterminated CDATA section";
                return call;
            }
            i = end + 3;
            continue;
        }
        if (const size_t close_len = match_end_tag(text, i, "function")) {
            i += close_len;
            closed = true;
        }
        if (text[i] != '<') {
            const size_t next = std::min(text.find('<', i), text.size());
            decode_xml_text(text.substr(i, next - i), &xml_error);
            if (!xml_error.empty()) {
                call.error = "invalid text inside <function>: " + xml_error;
                return call;
            }
            i = next;
            continue;
        }

        const size_t param_end = find_tag_end(text, i);
        if (param_end == std::string::npos) {
            call.error = "unterminated tag inside <function>";
            return call;
        }
        const std::string param_tag = text.substr(i + 1, param_end - i - 1);
        if (xml_tag_name(param_tag) != "param") {
            call.error = "only <param> is allowed inside <function>, got <" + xml_tag_name(param_tag) + ">";
            return call;
        }
        std::map<std::string, std::string> param_attrs;
        std::string param_attr_error;
        if (!parse_attributes(param_tag, param_attrs, &param_attr_error)) {
            call.error = "invalid <param> attributes: " + param_attr_error;
            return call;
        }
        const auto pname_it = param_attrs.find("name");
        if (pname_it == param_attrs.end() || pname_it->second.empty()) {
            call.error = "<param> missing name attribute";
            return call;
        }

        FcToolParam param;
        param.name = pname_it->second;

        if (param_tag.back() == '/') {
            param.is_empty_element = true;  // <param name="x"/>
            i = param_end + 1;
        } else {
            const size_t body_start = param_end + 1;
            size_t close_len = 0;
            std::string close_error;
            const size_t pclose = find_param_close(text, body_start, close_len, &close_error);
            if (pclose == std::string::npos) {
                call.error = close_error.empty() ? "missing </param> for '" + param.name + "'"
                                                 : "invalid <param> body: " + close_error;
                return call;
            }
            std::string text_error;
            param.text = decode_xml_text(text.substr(body_start, pclose - body_start), &text_error);
            if (!text_error.empty()) {
                call.error = "invalid <param> body: " + text_error;
                return call;
            }
            param.is_empty_element = param.text.empty();
            i = pclose + close_len;
        }

        if (schema != nullptr) {
            const auto type_it = schema->params.find(param.name);
            if (type_it == schema->params.end()) {
                call.error = "<param name=\"" + param.name + "\"> is not in the properties of '"
                           + call.name + "'";
                return call;
            }
            param.type = type_it->second;
        } else {
            param.type = FcParamType::Any;
        }

        auto same = std::find_if(call.params.begin(), call.params.end(),
                                 [&](const FcToolParam & p) { return p.name == param.name; });
        if (same != call.params.end()) {
            *same = param;
        } else {
            call.params.push_back(param);
        }
    }

    if (!skip_xml_ws_and_comments(text, i, &xml_error)) {
        call.error = "invalid tool call XML: " + xml_error;
        return call;
    }
    if (i < text.size()) {
        call.error = "junk after </function>: " + text.substr(i, 24);
        return call;
    }

    if (schema != nullptr) {
        for (const std::string & name : schema->required) {
            const bool present = std::any_of(call.params.begin(), call.params.end(),
                                             [&](const FcToolParam & p) { return p.name == name; });
            if (!present) {
                call.error = "missing required param '" + name + "' for '" + call.name + "'";
                return call;
            }
        }
    }

    std::string arguments = "{";
    for (size_t index = 0; index < call.params.size(); ++index) {
        const FcToolParam & param = call.params[index];
        std::string json;
        if (schema == nullptr) {
            json = json_escape(param.text);
        } else {
            const ojson & property = parameters.at("properties").at(param.name);
            std::vector<std::string> seen_refs;
            std::string cast_error;
            if (!cast_by_schema(param.text, param.is_empty_element, property, parameters, seen_refs, json,
                                cast_error)
                || !check_enum_const(json, property, parameters, cast_error)) {
                call.error = "param '" + param.name + "': " + cast_error;
                return call;
            }
        }
        if (index != 0) arguments += ",";
        arguments += json_escape(param.name);
        arguments += ":";
        arguments += json;
    }
    arguments += "}";
    call.arguments_json = std::move(arguments);
    return call;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

std::string FcToolCallManager::next_call_id() {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "fc_call_%06llu",
                  static_cast<unsigned long long>(next_id_));
    ++next_id_;
    return buffer;
}

FcClosedToolCall FcToolCallManager::register_tool_call(const std::string & wire,
                                                       const FcToolSchemas * schemas) {
    FcClosedToolCall closed;
    closed.call = fc_parse_tool_call(wire, schemas);
    closed.call_id = next_call_id();
    closed.parse_ok = closed.call.ok();

    State state;
    state.parse_ok = closed.parse_ok;
    states_[closed.call_id] = state;
    pending_started_.push_back(closed.call_id);

    if (!closed.parse_ok) {
        FcEvent event;
        event.type = FcEventType::ToolResponse;
        event.call_id = closed.call_id;
        event.content = std::string(kParseErrorMessage) + closed.call.error;
        pending_errors_.push_back(std::move(event));
    }
    return closed;
}

bool FcToolCallManager::queue_tool_response(const std::string & call_id,
                                            const std::string & content) {
    std::string ignored;
    return queue_tool_response(call_id, content, ignored);
}

bool FcToolCallManager::queue_tool_response(const std::string & call_id,
                                            const std::string & content,
                                            std::string & error) {
    error.clear();
    const auto it = states_.find(call_id);
    if (it == states_.end()) {
        error = "unknown tool_call_id: " + call_id;
        return false;
    }
    if (it->second.response_received) {
        error = "duplicate tool_response for tool_call_id: " + call_id;
        return false;
    }
    it->second.response_received = true;

    FcEvent event;
    event.type = FcEventType::ToolResponse;
    event.call_id = call_id;
    event.content = content;
    pending_client_.push_back(std::move(event));
    return true;
}

void FcToolCallManager::queue_standalone_event(const std::string & content,
                                               const std::string & event_id) {
    FcEvent event;
    event.type = FcEventType::StandaloneEvent;
    event.content = content;
    event.event_id = event_id;
    pending_client_.push_back(std::move(event));
}

std::vector<FcEvent> FcToolCallManager::take_events_for_unit() {
    return take_events_for_unit(SIZE_MAX);
}

std::vector<FcEvent> FcToolCallManager::take_events_for_unit(size_t max_client_events) {
    const size_t n_client = std::min(max_client_events, pending_client_.size());
    std::vector<FcEvent> events;
    events.reserve(pending_started_.size() + pending_errors_.size() + n_client);

    for (const std::string & call_id : pending_started_) {
        const auto it = states_.find(call_id);
        if (it != states_.end()) {
            it->second.started_sent = true;
        }
        FcEvent event;
        event.type = FcEventType::ToolStarted;
        event.call_id = call_id;
        events.push_back(std::move(event));
    }
    pending_started_.clear();

    for (FcEvent & event : pending_errors_) {
        events.push_back(std::move(event));
    }
    pending_errors_.clear();

    for (size_t i = 0; i < n_client; ++i) {
        events.push_back(std::move(pending_client_.front()));
        pending_client_.pop_front();
    }
    return events;
}

bool FcToolCallManager::has_pending_state() const {
    if (!pending_started_.empty() || !pending_errors_.empty() || !pending_client_.empty()) {
        return true;
    }
    return has_active_calls();
}

bool FcToolCallManager::has_active_calls() const {
    for (const auto & entry : states_) {
        if (entry.second.parse_ok && !entry.second.response_received) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// budget
// ---------------------------------------------------------------------------

int FcBudgetSchedule::budget_for(int unit_index, bool speaking) const {
    const std::vector<int> & budgets = speaking ? non_spoken_speaking : non_spoken_listening;
    if (budgets.empty()) {
        return speaking ? kDefaultSpeaking : kDefaultListening;
    }
    const size_t index = unit_index <= 0
        ? 0
        : std::min(static_cast<size_t>(unit_index), budgets.size() - 1);
    return budgets[index];
}

bool FcBudgetSchedule::validate(std::string & error) const {
    error.clear();
    auto check = [&](const std::vector<int> & budgets, const char * name) {
        for (size_t i = 0; i < budgets.size(); ++i) {
            if (budgets[i] == -1 || budgets[i] >= 1) continue;
            error = std::string(name) + "[" + std::to_string(i) + "] = "
                  + std::to_string(budgets[i]) + "; each budget must be >= 1 or -1 (unlimited)";
            return false;
        }
        return true;
    };
    return check(non_spoken_listening, "non_spoken_listening")
        && check(non_spoken_speaking, "non_spoken_speaking");
}

}  // namespace fc
}  // namespace omni

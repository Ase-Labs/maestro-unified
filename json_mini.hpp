/*
 * json_mini.hpp - minimal JSON parser/serializer.
 *
 * Replaces v1's "find quoted key, find next quoted value" approach which
 * silently broke on nested objects, arrays and comments. Supports:
 *   - objects, arrays, strings (with \uXXXX and \n/\t escapes),
 *     numbers (parsed as double), booleans, null
 *   - line comments (// ...) and block comments (/* ... *_/) as a
 *     pragmatic extension - config.json users find these natural
 *
 * Not optimised for very large documents (the daemon's biggest JSON is
 * a few kilobytes), but correct and self-contained. Heap allocations are
 * proportional to nesting + value count.
 *
 * Usage:
 *   maestro::Json j;
 *   if (maestro::Json::parse(text, j)) {
 *       std::string p = j.get("gpu_python_exe").as_string();
 *   }
 */
#ifndef MAESTRO_JSON_MINI_HPP
#define MAESTRO_JSON_MINI_HPP

#include <cctype>
#include <cstdint>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace maestro {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() = default;

    Type type() const { return type_; }

    bool                              is_null()   const { return type_ == Type::Null;   }
    bool                              is_bool()   const { return type_ == Type::Bool;   }
    bool                              is_number() const { return type_ == Type::Number; }
    bool                              is_string() const { return type_ == Type::String; }
    bool                              is_array()  const { return type_ == Type::Array;  }
    bool                              is_object() const { return type_ == Type::Object; }

    bool                              as_bool()   const { return b_; }
    double                            as_number() const { return n_; }
    const std::string&                as_string() const { return s_; }
    const std::vector<Json>&          as_array()  const { return a_; }
    const std::map<std::string, Json>& as_object() const { return o_; }

    /* Convenience: returns a default-constructed (null) Json if missing. */
    const Json& get(const std::string& key) const {
        static const Json kNull;
        if (type_ != Type::Object) return kNull;
        auto it = o_.find(key);
        return it == o_.end() ? kNull : it->second;
    }

    std::string string_or(const std::string& def) const {
        return type_ == Type::String ? s_ : def;
    }
    double number_or(double def) const {
        return type_ == Type::Number ? n_ : def;
    }
    bool bool_or(bool def) const {
        return type_ == Type::Bool ? b_ : def;
    }

    /* Mutators - used by serializer and by tests. */
    static Json make_string(std::string s) { Json j; j.type_ = Type::String; j.s_ = std::move(s); return j; }
    static Json make_number(double v)      { Json j; j.type_ = Type::Number; j.n_ = v;            return j; }
    static Json make_bool(bool v)          { Json j; j.type_ = Type::Bool;   j.b_ = v;            return j; }

    void set(const std::string& key, Json v) {
        if (type_ != Type::Object) { type_ = Type::Object; o_.clear(); }
        o_[key] = std::move(v);
    }

    std::string dump() const {
        std::ostringstream out;
        dump_(out);
        return out.str();
    }

    /* Returns true on success; on failure j is set to null and error
       contains the first byte offset where parsing went wrong. */
    static bool parse(const std::string& text, Json& out, std::string* error = nullptr) {
        Parser p(text);
        p.skip_ws();
        bool ok = p.parse_value(out);
        if (ok) {
            p.skip_ws();
            if (p.pos_ != text.size()) ok = false;
        }
        if (!ok) {
            out = Json();
            if (error) *error = "parse failure at byte " + std::to_string(p.pos_);
        }
        return ok;
    }

private:
    Type                              type_ = Type::Null;
    bool                              b_    = false;
    double                            n_    = 0.0;
    std::string                       s_;
    std::vector<Json>                 a_;
    std::map<std::string, Json>       o_;

    void dump_(std::ostringstream& out) const {
        switch (type_) {
            case Type::Null:   out << "null"; break;
            case Type::Bool:   out << (b_ ? "true" : "false"); break;
            case Type::Number: {
                if ((double)(int64_t)n_ == n_) out << (int64_t)n_;
                else                            out << n_;
                break;
            }
            case Type::String: dump_string_(out, s_); break;
            case Type::Array: {
                out << '['; bool first = true;
                for (const auto& x : a_) { if (!first) out << ','; x.dump_(out); first = false; }
                out << ']'; break;
            }
            case Type::Object: {
                out << '{'; bool first = true;
                for (const auto& kv : o_) {
                    if (!first) out << ',';
                    dump_string_(out, kv.first); out << ':'; kv.second.dump_(out);
                    first = false;
                }
                out << '}'; break;
            }
        }
    }

    static void dump_string_(std::ostringstream& out, const std::string& s) {
        out << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out << "\\\""; break;
                case '\\': out << "\\\\"; break;
                case '\n': out << "\\n";  break;
                case '\r': out << "\\r";  break;
                case '\t': out << "\\t";  break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out << buf;
                    } else {
                        out << (char)c;
                    }
            }
        }
        out << '"';
    }

    struct Parser {
        const std::string& t_;
        size_t pos_ = 0;
        explicit Parser(const std::string& t) : t_(t) {}

        void skip_ws() {
            while (pos_ < t_.size()) {
                char c = t_[pos_];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { pos_++; continue; }
                // line comment
                if (c == '/' && pos_ + 1 < t_.size() && t_[pos_+1] == '/') {
                    pos_ += 2;
                    while (pos_ < t_.size() && t_[pos_] != '\n') pos_++;
                    continue;
                }
                // block comment
                if (c == '/' && pos_ + 1 < t_.size() && t_[pos_+1] == '*') {
                    pos_ += 2;
                    while (pos_ + 1 < t_.size() &&
                           !(t_[pos_] == '*' && t_[pos_+1] == '/')) pos_++;
                    if (pos_ + 1 < t_.size()) pos_ += 2;
                    continue;
                }
                break;
            }
        }

        bool parse_value(Json& out) {
            skip_ws();
            if (pos_ >= t_.size()) return false;
            char c = t_[pos_];
            if (c == '"') return parse_string(out);
            if (c == '{') return parse_object(out);
            if (c == '[') return parse_array(out);
            if (c == 't' || c == 'f') return parse_bool(out);
            if (c == 'n') return parse_null(out);
            return parse_number(out);
        }

        bool parse_string(Json& out) {
            if (t_[pos_] != '"') return false;
            std::string s;
            pos_++;
            while (pos_ < t_.size()) {
                char c = t_[pos_++];
                if (c == '"') { out = Json::make_string(std::move(s)); return true; }
                if (c == '\\') {
                    if (pos_ >= t_.size()) return false;
                    char e = t_[pos_++];
                    switch (e) {
                        case '"':  s += '"';  break;
                        case '\\': s += '\\'; break;
                        case '/':  s += '/';  break;
                        case 'b':  s += '\b'; break;
                        case 'f':  s += '\f'; break;
                        case 'n':  s += '\n'; break;
                        case 'r':  s += '\r'; break;
                        case 't':  s += '\t'; break;
                        case 'u': {
                            if (pos_ + 4 > t_.size()) return false;
                            unsigned cp = 0;
                            for (int i = 0; i < 4; ++i) {
                                cp <<= 4;
                                char h = t_[pos_++];
                                if      (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                                else if (h >= 'a' && h <= 'f') cp |= (unsigned)(10 + h - 'a');
                                else if (h >= 'A' && h <= 'F') cp |= (unsigned)(10 + h - 'A');
                                else return false;
                            }
                            // simple UTF-8 emission
                            if (cp < 0x80) s += (char)cp;
                            else if (cp < 0x800) {
                                s += (char)(0xc0 | (cp >> 6));
                                s += (char)(0x80 | (cp & 0x3f));
                            } else {
                                s += (char)(0xe0 |  (cp >> 12));
                                s += (char)(0x80 | ((cp >> 6) & 0x3f));
                                s += (char)(0x80 |  (cp & 0x3f));
                            }
                            break;
                        }
                        default: return false;
                    }
                } else {
                    s += c;
                }
            }
            return false;
        }

        bool parse_number(Json& out) {
            size_t start = pos_;
            if (pos_ < t_.size() && (t_[pos_] == '+' || t_[pos_] == '-')) pos_++;
            while (pos_ < t_.size() &&
                   (std::isdigit((unsigned char)t_[pos_]) ||
                    t_[pos_] == '.' || t_[pos_] == 'e' || t_[pos_] == 'E' ||
                    t_[pos_] == '+' || t_[pos_] == '-')) pos_++;
            if (pos_ == start) return false;
            try {
                out = Json::make_number(std::stod(t_.substr(start, pos_ - start)));
            } catch (...) {
                return false;
            }
            return true;
        }

        bool parse_bool(Json& out) {
            if (t_.compare(pos_, 4, "true") == 0) {
                pos_ += 4; out = Json::make_bool(true); return true;
            }
            if (t_.compare(pos_, 5, "false") == 0) {
                pos_ += 5; out = Json::make_bool(false); return true;
            }
            return false;
        }

        bool parse_null(Json& out) {
            if (t_.compare(pos_, 4, "null") == 0) { pos_ += 4; out = Json(); return true; }
            return false;
        }

        bool parse_array(Json& out) {
            if (t_[pos_] != '[') return false;
            pos_++;
            Json arr;
            arr.type_ = Type::Array;
            skip_ws();
            if (pos_ < t_.size() && t_[pos_] == ']') { pos_++; out = std::move(arr); return true; }
            while (pos_ < t_.size()) {
                Json item;
                if (!parse_value(item)) return false;
                arr.a_.push_back(std::move(item));
                skip_ws();
                if (pos_ < t_.size() && t_[pos_] == ',') { pos_++; skip_ws(); continue; }
                if (pos_ < t_.size() && t_[pos_] == ']') { pos_++; out = std::move(arr); return true; }
                return false;
            }
            return false;
        }

        bool parse_object(Json& out) {
            if (t_[pos_] != '{') return false;
            pos_++;
            Json obj;
            obj.type_ = Type::Object;
            skip_ws();
            if (pos_ < t_.size() && t_[pos_] == '}') { pos_++; out = std::move(obj); return true; }
            while (pos_ < t_.size()) {
                skip_ws();
                Json key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos_ >= t_.size() || t_[pos_] != ':') return false;
                pos_++;
                Json val;
                if (!parse_value(val)) return false;
                obj.o_[key.as_string()] = std::move(val);
                skip_ws();
                if (pos_ < t_.size() && t_[pos_] == ',') { pos_++; continue; }
                if (pos_ < t_.size() && t_[pos_] == '}') { pos_++; out = std::move(obj); return true; }
                return false;
            }
            return false;
        }
    };
};

} // namespace maestro

#endif // MAESTRO_JSON_MINI_HPP

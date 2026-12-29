package result

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"reflect"
	"regexp"
	"sort"
	"strings"
	"testing"
)

// A small JSON Schema validator for the tests: the subset of draft 2020-12
// that the methodology repo's result schema uses. Any other keyword is an
// error, so a constraint is never skipped silently. CI also validates the
// written files with a full validator (check-jsonschema).

type schemaValidator struct {
	root map[string]any
}

// annotations are keywords that never constrain a value.
var annotations = map[string]bool{"$schema": true, "$id": true, "$comment": true, "title": true, "description": true, "format": true}

func loadSchema(t *testing.T, path string) *schemaValidator {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var root map[string]any
	if err := json.Unmarshal(b, &root); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return &schemaValidator{root: root}
}

// validate returns every way doc breaks the schema (none when it's valid).
func (v *schemaValidator) validate(doc []byte) []string {
	d := json.NewDecoder(bytes.NewReader(doc))
	d.UseNumber()
	var val any
	if err := d.Decode(&val); err != nil {
		return []string{err.Error()}
	}
	return v.check(v.root, val, "$")
}

func (v *schemaValidator) resolve(ref string) (any, error) {
	if !strings.HasPrefix(ref, "#/") {
		return nil, fmt.Errorf("unsupported $ref %q", ref)
	}
	var cur any = v.root
	for _, part := range strings.Split(ref[2:], "/") {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("bad $ref %q", ref)
		}
		if cur, ok = m[part]; !ok {
			return nil, fmt.Errorf("bad $ref %q", ref)
		}
	}
	return cur, nil
}

func (v *schemaValidator) check(schema any, val any, path string) []string {
	if b, ok := schema.(bool); ok {
		if b {
			return nil
		}
		return []string{path + ": not allowed"}
	}
	s, ok := schema.(map[string]any)
	if !ok {
		return []string{path + ": schema is not an object"}
	}
	var errs []string
	fail := func(format string, args ...any) { errs = append(errs, path+": "+fmt.Sprintf(format, args...)) }
	keys := make([]string, 0, len(s))
	for k := range s {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	obj, isObj := val.(map[string]any)
	arr, isArr := val.([]any)
	str, isStr := val.(string)
	num, isNum := val.(json.Number)
	for _, k := range keys {
		kw := s[k]
		switch k {
		case "$ref":
			target, err := v.resolve(kw.(string))
			if err != nil {
				fail("%v", err)
				continue
			}
			errs = append(errs, v.check(target, val, path)...)
		case "$defs":
		case "type":
			var types []string
			switch tv := kw.(type) {
			case string:
				types = []string{tv}
			case []any:
				for _, x := range tv {
					types = append(types, x.(string))
				}
			}
			okType := false
			for _, ty := range types {
				okType = okType || isType(val, ty)
			}
			if !okType {
				fail("type %v, want %v", typeName(val), types)
			}
		case "const":
			if !jsonEqual(val, kw) {
				fail("is %v, want %v", val, kw)
			}
		case "enum":
			found := false
			for _, e := range kw.([]any) {
				found = found || jsonEqual(val, e)
			}
			if !found {
				fail("%v is not one of %v", val, kw)
			}
		case "required":
			if isObj {
				for _, r := range kw.([]any) {
					if _, ok := obj[r.(string)]; !ok {
						fail("missing %q", r)
					}
				}
			}
		case "properties":
			if isObj {
				props := kw.(map[string]any)
				for name, sub := range props {
					if pv, ok := obj[name]; ok {
						errs = append(errs, v.check(sub, pv, path+"."+name)...)
					}
				}
			}
		case "additionalProperties":
			if isObj {
				props, _ := s["properties"].(map[string]any)
				for name, pv := range obj {
					if _, ok := props[name]; !ok {
						errs = append(errs, v.check(kw, pv, path+"."+name)...)
					}
				}
			}
		case "items":
			if isArr {
				for i, x := range arr {
					errs = append(errs, v.check(kw, x, fmt.Sprintf("%s[%d]", path, i))...)
				}
			}
		case "minItems", "maxItems":
			if isArr {
				n := int(kw.(float64))
				if (k == "minItems" && len(arr) < n) || (k == "maxItems" && len(arr) > n) {
					fail("%d items, %s %d", len(arr), k, n)
				}
			}
		case "uniqueItems":
			if isArr && kw.(bool) {
				for i := range arr {
					for j := i + 1; j < len(arr); j++ {
						if jsonEqual(arr[i], arr[j]) {
							fail("items %d and %d are equal", i, j)
						}
					}
				}
			}
		case "minimum":
			if isNum {
				f, _ := num.Float64()
				if f < kw.(float64) {
					fail("%v < minimum %v", f, kw)
				}
			}
		case "minLength":
			if isStr && len([]rune(str)) < int(kw.(float64)) {
				fail("shorter than %v", kw)
			}
		case "pattern":
			if isStr && !regexp.MustCompile(kw.(string)).MatchString(str) {
				fail("%q doesn't match %s", str, kw)
			}
		case "oneOf":
			matched := 0
			var why []string
			for i, sub := range kw.([]any) {
				e := v.check(sub, val, path)
				if len(e) == 0 {
					matched++
				} else {
					why = append(why, fmt.Sprintf("[%d] %s", i, e[0]))
				}
			}
			if matched != 1 {
				fail("matches %d of oneOf, want 1 (%s)", matched, strings.Join(why, "; "))
			}
		default:
			if !annotations[k] {
				fail("schema keyword %q isn't supported by this validator", k)
			}
		}
	}
	return errs
}

func isType(val any, ty string) bool {
	switch ty {
	case "null":
		return val == nil
	case "boolean":
		_, ok := val.(bool)
		return ok
	case "string":
		_, ok := val.(string)
		return ok
	case "object":
		_, ok := val.(map[string]any)
		return ok
	case "array":
		_, ok := val.([]any)
		return ok
	case "number":
		_, ok := val.(json.Number)
		return ok
	case "integer":
		n, ok := val.(json.Number)
		if !ok {
			return false
		}
		f, err := n.Float64()
		return err == nil && f == math.Trunc(f)
	}
	return false
}

func typeName(val any) string {
	if val == nil {
		return "null"
	}
	return reflect.TypeOf(val).String()
}

// jsonEqual compares a decoded document value (numbers as json.Number) with a
// schema value (numbers as float64).
func jsonEqual(a, b any) bool {
	if n, ok := a.(json.Number); ok {
		f, _ := n.Float64()
		bf, ok := b.(float64)
		return ok && f == bf
	}
	return reflect.DeepEqual(a, b)
}

// The validator itself: it must catch what the schema forbids.
func TestSchemaValidatorCatchesErrors(t *testing.T) {
	v := &schemaValidator{root: map[string]any{
		"type": "object", "additionalProperties": false, "required": []any{"a"},
		"properties": map[string]any{
			"a": map[string]any{"type": "array", "minItems": 2.0, "items": map[string]any{"type": "integer", "minimum": 0.0}},
			"b": map[string]any{"oneOf": []any{map[string]any{"type": "null"}, map[string]any{"const": "x"}}},
		},
	}}
	if errs := v.validate([]byte(`{"a":[1,2],"b":"x"}`)); len(errs) != 0 {
		t.Errorf("valid document rejected: %v", errs)
	}
	for _, bad := range []string{`{"b":null}`, `{"a":[1]}`, `{"a":[1,-2]}`, `{"a":[1,2.5]}`, `{"a":[1,2],"c":1}`, `{"a":[1,2],"b":"y"}`} {
		if errs := v.validate([]byte(bad)); len(errs) == 0 {
			t.Errorf("%s accepted", bad)
		}
	}
	v.root["if"] = map[string]any{}
	if errs := v.validate([]byte(`{"a":[1,2]}`)); len(errs) == 0 {
		t.Error("an unsupported keyword was ignored")
	}
}

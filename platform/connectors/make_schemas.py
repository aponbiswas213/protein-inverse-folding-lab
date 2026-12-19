"""Generate JSON Schemas + example JSON from models.py. Run: python -m connectors.make_schemas"""
import json, os
from dataclasses import fields
from .models import MESSAGE_TYPES, SCHEMA_VERSION, FORBIDDEN_LEAKAGE_FIELDS
from .examples import EXAMPLES

HERE = os.path.dirname(os.path.abspath(__file__))
TYPEMAP = {"str": "string", "int": "integer", "float": "number", "bool": "boolean",
           "list": "array", "dict": "object"}

def schema_for(cls):
    props = {}
    for f in fields(cls):
        t = str(f.type).replace(" | None", "").replace("typing.", "")
        base = t.split("[")[0]
        props[f.name] = {"type": [TYPEMAP.get(base, "string"), "null"]} if "None" in str(f.type) or f.default is None else {"type": TYPEMAP.get(base, "string")}
    props["schema_version"] = {"const": SCHEMA_VERSION}
    props["message_type"] = {"const": cls.__name__}
    props["provenance"] = {"type": "object", "required": ["source", "status"],
        "properties": {"source": {"type": "string"},
                       "status": {"enum": ["trained", "measured", "prototype", "null", "assumed", "pending"]},
                       "model": {"type": ["string", "null"]}, "dataset": {"type": ["string", "null"]},
                       "dataset_size": {"type": ["string", "null"]}, "licence": {"type": ["string", "null"]},
                       "notes": {"type": ["string", "null"]}}}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": f"protein-platform/{cls.__name__}/{SCHEMA_VERSION}",
            "title": cls.__name__, "type": "object",
            "required": ["protein_id", "provenance", "schema_version", "message_type"],
            "properties": props,
            "not": {"anyOf": [{"required": [k]} for k in sorted(FORBIDDEN_LEAKAGE_FIELDS)]}}

if __name__ == "__main__":
    for name, cls in MESSAGE_TYPES.items():
        with open(os.path.join(HERE, "schemas", f"{name}.schema.json"), "w") as fh:
            json.dump(schema_for(cls), fh, indent=2)
    for ex in EXAMPLES:
        ex.validate()
        with open(os.path.join(HERE, "examples", f"{ex.message_type}.json"), "w") as fh:
            json.dump(ex.to_dict(), fh, indent=2)
    print(f"wrote {len(MESSAGE_TYPES)} schemas, {len(EXAMPLES)} examples")

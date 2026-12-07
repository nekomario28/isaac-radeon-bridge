#!/usr/bin/env python3
import json,sys
if len(sys.argv)!=3: raise SystemExit("usage: classification-field.py file.json field")
obj=json.load(open(sys.argv[1],encoding="utf-8")); value=obj.get(sys.argv[2])
if value is None: raise SystemExit(2)
print(value)

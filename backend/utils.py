

import ast
import json
import pandas as pd
from typing import List, Any, Dict, Optional


def parse_json_column(val: Any):
    if pd.isna(val):
        return []
    if isinstance(val, (list, dict)):
        return val
    try:
        return ast.literal_eval(val)
    except Exception:
        try:
            return json.loads(val)
        except Exception:
            return []


def extract_names(list_of_dicts, key="name"):
    names = []
    for item in list_of_dicts:
        if isinstance(item, dict) and key in item:
            names.append(str(item[key]))
    return names

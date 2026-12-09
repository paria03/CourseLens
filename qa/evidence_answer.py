"""Build answers from checked quotations and limited, locally computed arithmetic."""
import ast
import math
import re


def _math_text(text):
    return re.sub(r"\s+", "", text).replace("×", "*").replace("−", "-")


def _calculation(calculation, quotes):
    if not isinstance(calculation, dict) or set(calculation) != {"formula", "values", "rule_quote"}:
        raise ValueError("Invalid calculation")
    formula = calculation["formula"]
    rule = calculation["rule_quote"]
    if not isinstance(formula, str) or not formula.strip() or len(formula) > 150:
        raise ValueError("Invalid formula")
    pattern = r"(?<![\w/()+*-])" + re.escape(_math_text(formula)) + r"(?![\w/()+*-])"
    if not isinstance(rule, dict) or set(rule) != {"chunk_id", "text"} or not isinstance(rule["text"], str):
        raise ValueError("Invalid rule quote")
    rule_is_quoted = any(rule["chunk_id"] == q["chunk_id"] and rule["text"] in q["text"] for q in quotes)
    if not rule_is_quoted or not re.search(pattern, _math_text(rule["text"])):
        raise ValueError("Formula is not quoted from the evidence")
    values = calculation["values"]
    if not isinstance(values, list) or len(values) > 10:
        raise ValueError("Invalid values")
    evidence = "\n".join(q["text"] for q in quotes)
    supplied_numbers = [float(n) for n in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\w|\.\d)", evidence)]
    bindings = {}
    for item in values:
        if not isinstance(item, dict) or set(item) != {"name", "value"}:
            raise ValueError("Invalid value binding")
        name, value = item["name"], item["value"]
        if not isinstance(name, str) or not name.isidentifier() or name in bindings:
            raise ValueError("Invalid variable")
        if type(value) not in (int, float) or not math.isfinite(value) or value not in supplied_numbers:
            raise ValueError("Value is not in the quoted evidence")
        bindings[name] = value
    tree = ast.parse(_math_text(formula), mode="eval")
    if len(list(ast.walk(tree))) > 40:
        raise ValueError("Calculation is too long")
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    if names != set(bindings):
        raise ValueError("Variables do not match the formula")

    def number(node):
        # No eval(), functions, powers, attributes or Python statements.
        if isinstance(node, ast.Name):
            return bindings[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if node.value in supplied_numbers:
                return node.value
        if isinstance(node, ast.BinOp):
            left, right = number(node.left), number(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError("Unsupported arithmetic")

    result = number(tree.body)
    if not math.isfinite(result) or abs(result) > 1e12:
        raise ValueError("Calculation is outside supported limits")
    expression = formula
    for name, value in bindings.items():
        expression = re.sub(r"\b" + re.escape(name) + r"\b", f"{value:g}", expression)
    return f"Calculation: {expression} = {result:g}"


def build_evidence_answer(data, passages):
    """Return (answer, source IDs). Never return the model's draft explanation."""
    if not isinstance(data, dict) or set(data) != {"status", "quotes", "calculation"}:
        raise ValueError("Invalid evidence answer")
    status, quotes = data["status"], data["quotes"]
    if not isinstance(quotes, list):
        raise ValueError("Quotes must be a list")
    if status == "insufficient_evidence":
        if quotes or data["calculation"] is not None:
            raise ValueError("Contradictory refusal")
        return None, []
    if status != "answered" or not quotes or len(quotes) > 6:
        raise ValueError("Missing evidence")
    by_id = {p["chunk_id"]: p for p in passages}
    source_ids, parts = [], []
    for quote in quotes:
        if not isinstance(quote, dict) or set(quote) != {"chunk_id", "text"}:
            raise ValueError("Invalid quotation")
        chunk_id, text = quote["chunk_id"], quote["text"]
        if not isinstance(chunk_id, str) or chunk_id not in by_id:
            raise ValueError("Unknown quotation source")
        if not isinstance(text, str) or not text.strip() or text not in by_id[chunk_id]["text"]:
            raise ValueError("Quotation is not present in the evidence")
        if chunk_id not in source_ids:
            source_ids.append(chunk_id)
            # A substring can drop an earlier condition or caveat. Show its
            # entire supplied passage, once, so that context stays attached.
            parts.append('“' + by_id[chunk_id]["text"] + '”')
    if data["calculation"] is not None:
        parts.append(_calculation(data["calculation"], quotes))
    label = "From the reviewed course material (including team transcriptions and notes):"
    return label + "\n\n" + "\n\n".join(parts), source_ids

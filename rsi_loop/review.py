"""Conservative edit-scope checks, NOT a security or semantic code reviewer.

Candidate code is never imported during review. The configured top-level edit
sites are the only editable nodes; task guards and imports remain fixed.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path


_GENERATED_SITES = {"assignment:GRASP_MULTS", "assignment:LIFT_LADDER",
                    "assignment:R_up", "function:grasp_and_lift"}
# A separate, deliberately small profile for the unchanged dustbin program.
# Success/holding thresholds, helper code and attempt counts remain fixed.
_BIN_MOTION_LITERALS = {
    "assignment:GRIP_RAISE": (None, 0.02, 0.10),
    "assignment:APPROACHES": (3, 0.02, 0.15),
    "assignment:STEP": (None, 0.01, 0.05),
    "assignment:ABOVE": (None, 0.08, 0.20),
    "assignment:LIFT_UP": (None, 0.08, 0.18),
    "assignment:CARRY_UPS": (3, 0.10, 0.35),
    "assignment:RELEASE_UP": (None, 0.02, 0.12),
}
_GENERATED_CALLS = {
    "grasp_point", "goto_pose", "close_gripper", "lift_and_check",
    "bottle_pose", "neck_axis", "grasp_wrist", "print", "show",
    "float", "round", "abs", "min", "max", "len",
}
_GENERATED_NUMPY_CALLS = {"np.array", "np.asarray", "np.linalg.norm"}
_GENERATED_PROTECTED = _GENERATED_CALLS | {
    "np", "enumerate", "min_rise", "MIN_RISE", "DESCENT", "mults", "lifts",
}


def _attribute_path(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _attribute_path(node.value)
        return parent + "." + node.attr if parent else None
    return None


def _bounded_generated_iterator(node: ast.AST, *, enumerate_ok: bool = True) -> bool:
    if isinstance(node, ast.Name):
        return node.id in {"mults", "lifts"}
    if isinstance(node, (ast.List, ast.Tuple)):
        try:
            values = ast.literal_eval(node)
            return (1 <= len(values) <= 6 and
                    all(type(value) in (int, float) and math.isfinite(value) for value in values))
        except (ValueError, TypeError, OverflowError):
            return False
    return (enumerate_ok and isinstance(node, ast.Call) and
            isinstance(node.func, ast.Name) and node.func.id == "enumerate" and
            len(node.args) == 1 and not node.keywords and
            _bounded_generated_iterator(node.args[0], enumerate_ok=False))


def _generated_function_reasons(before: ast.AST, node: ast.AST) -> list[str]:
    """A small reviewable repair grammar, not a Python security sandbox."""
    reasons = []
    if (type(node) is not type(before) or not isinstance(node, ast.FunctionDef) or
            [ast.dump(item) for item in node.decorator_list] !=
            [ast.dump(item) for item in before.decorator_list] or
            (ast.dump(node.returns) if node.returns else None) !=
            (ast.dump(before.returns) if before.returns else None) or
            node.type_comment != before.type_comment or
            [ast.dump(item) for item in getattr(node, "type_params", [])] !=
            [ast.dump(item) for item in getattr(before, "type_params", [])]):
        reasons.append("Generated function kind, decorators and return annotations must remain fixed")
    loops = [child for child in ast.walk(node) if isinstance(child, (ast.For, ast.AsyncFor))]
    if len(loops) > 2:
        reasons.append("Generated repair permits at most two bounded for loops")
    enumerate_calls = set()
    for loop in loops:
        if isinstance(loop, ast.AsyncFor) or not _bounded_generated_iterator(loop.iter):
            reasons.append("Generated for iterator must be unchanged mults/lifts or at most six numeric literals")
        elif isinstance(loop.iter, ast.Call):
            enumerate_calls.add(id(loop.iter))
    blocked = (ast.ClassDef, ast.Lambda, ast.While, ast.ListComp, ast.SetComp,
               ast.DictComp, ast.GeneratorExp, ast.Import, ast.ImportFrom,
               ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.Try,
               ast.Await, ast.Yield, ast.YieldFrom, ast.Delete, ast.NamedExpr,
               ast.AnnAssign, ast.Match, ast.Raise, ast.Assert)
    if hasattr(ast, "TryStar"):
        blocked += (ast.TryStar,)
    for child in ast.walk(node):
        if (child is not node and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))) or isinstance(child, blocked):
            reasons.append("Unsupported generated repair construct: " + type(child).__name__)
        if isinstance(child, ast.Name):
            if "__" in child.id:
                reasons.append("Generated repair cannot use dunder names")
            if isinstance(child.ctx, (ast.Store, ast.Del)) and child.id in _GENERATED_PROTECTED:
                reasons.append("Generated repair cannot rebind helper, threshold or bounded ladder: " + child.id)
        if isinstance(child, ast.Attribute):
            path = _attribute_path(child)
            if "__" in child.attr or isinstance(child.ctx, (ast.Store, ast.Del)):
                reasons.append("Generated repair cannot use dunder attributes or attribute writes")
            elif path not in _GENERATED_NUMPY_CALLS | {"np.linalg"}:
                reasons.append("Generated attribute access outside the declared NumPy operations")
        if isinstance(child, ast.Subscript) and isinstance(child.ctx, (ast.Store, ast.Del)):
            reasons.append("Generated repair cannot mutate objects through subscript writes")
        if isinstance(child, ast.Starred) or (isinstance(child, ast.keyword) and child.arg is None):
            reasons.append("Generated repair cannot use argument or assignment unpacking stars")
        if isinstance(child, ast.Call):
            direct = isinstance(child.func, ast.Name) and child.func.id in _GENERATED_CALLS
            numpy = isinstance(child.func, ast.Attribute) and _attribute_path(child.func) in _GENERATED_NUMPY_CALLS
            if not (direct or numpy or id(child) in enumerate_calls):
                reasons.append("Generated repair call is outside the fixed helper whitelist")
    return sorted(set(reasons))


def _nodes(tree: ast.Module) -> tuple[list[str], dict[str, ast.AST]]:
    order, mapping = [], {}
    for index, node in enumerate(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            key = "function:" + node.name
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name)):
            key = "assignment:" + node.targets[0].id
        else:
            key = f"fixed:{index}:{type(node).__name__}"
        if key in mapping:
            raise ValueError(f"Duplicate top-level edit site: {key}")
        order.append(key)
        mapping[key] = node
    return order, mapping


def review_program(parent: Path, candidate: Path, policy: dict) -> dict:
    generated_strict = policy.get("generated_strict") is True
    try:
        p_order, p_nodes = _nodes(ast.parse(parent.read_text(encoding="utf-8-sig")))
        c_order, c_nodes = _nodes(ast.parse(candidate.read_text(encoding="utf-8-sig")))
    except (SyntaxError, ValueError, UnicodeError) as error:
        return {"passed": False, "changed_sites": [], "reasons": [str(error)]}
    if p_order != c_order:
        return {"passed": False, "changed_sites": [],
                "reasons": ["Top-level nodes were added, removed, or reordered"]}
    changed = [key for key in p_order
               if ast.dump(p_nodes[key]) != ast.dump(c_nodes[key])]
    reasons = []
    allowed = set(policy.get("allowed_sites", []))
    if not changed:
        reasons.append("No executable AST change")
    for key in changed:
        if key not in allowed:
            reasons.append(f"Edit outside allowed scope: {key}")
            continue
        node = c_nodes[key]
        bin_profile = (generated_strict and policy.get("generated_profile") == "bin-motion-parameters-v1"
                       and key in _BIN_MOTION_LITERALS)
        if bin_profile:
            try:
                length, low, high = _BIN_MOTION_LITERALS[key]
                value = ast.literal_eval(node.value)
                if length is None:
                    values = [value]
                elif isinstance(value, (tuple, list)) and len(value) == length:
                    values = value
                else:
                    raise ValueError("Motion ladder length must remain fixed")
                if any(type(item) not in (int, float) or not math.isfinite(item)
                       or not low <= item <= high for item in values):
                    raise ValueError("Motion parameter is outside its frozen numeric range")
            except (ValueError, TypeError, SyntaxError, OverflowError) as error:
                reasons.append(f"{key}: {error}")
        if generated_strict and key not in _GENERATED_SITES and not bin_profile:
            reasons.append("Generated repair edit site has no qualified strict contract: " + key)
            continue
        if key == "assignment:R_up":
            permitted = [ast.dump(ast.parse(expression, mode="eval").body)
                         for expression in ("upright_rotation(axis)",
                                            "upright_rotation(grip['axis_used'])")]
            if ast.dump(node.value) not in permitted:
                reasons.append("R_up must use the original or explicitly propagated grasp axis")
        if key in ("assignment:GRASP_MULTS", "assignment:LIFT_LADDER"):
            try:
                values = ast.literal_eval(node.value)
                high = 4.0 if key.endswith("GRASP_MULTS") else 0.25
                if (not isinstance(values, (tuple, list)) or not 1 <= len(values) <= 6
                        or any(type(x) not in (int, float) or not 0 < x <= high for x in values)):
                    raise ValueError("Out-of-range numeric ladder")
            except (ValueError, TypeError, SyntaxError) as error:
                reasons.append(f"{key}: {error}")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            before = p_nodes[key]
            if generated_strict:
                reasons.extend(_generated_function_reasons(before, node))
            if ast.dump(node.args) != ast.dump(before.args):
                reasons.append(f"Function call signature changed: {key}")
            if key == "function:grasp_and_lift":
                def lift_calls(body):
                    return [part for part in ast.walk(body) if isinstance(part, ast.Call)
                            and isinstance(part.func, ast.Name) and part.func.id == "lift_and_check"]
                calls = lift_calls(node)
                if (len(calls) != len(lift_calls(before))
                        or any(len(call.args) != 4 or call.keywords
                               or not isinstance(call.args[3], ast.Name)
                               or call.args[3].id != "min_rise" for call in calls)):
                    reasons.append("The lift success check and min_rise argument must remain intact")
                protected = {"min_rise", "MIN_RISE", "lift_and_check"}
                if any(isinstance(part, ast.Name) and isinstance(part.ctx, (ast.Store, ast.Del))
                       and part.id in protected for part in ast.walk(node)):
                    reasons.append("Cannot rebind the lift success threshold or checker")
            for child in ast.walk(node):
                if isinstance(child, (ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom)):
                    reasons.append(f"New function body contains unsupported scope/import: {key}")
                    break
                if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                        and child.func.id in {"exec", "eval", "compile", "__import__"}):
                    reasons.append(f"Dynamic code execution is outside this prototype: {key}")
                    break
    return {"passed": not reasons, "changed_sites": changed, "reasons": reasons,
            "review_kind": "generated_restricted_subset" if generated_strict else "static_scope_only",
            "limitation": "Does not prove physical correctness or replace independent semantic review"}

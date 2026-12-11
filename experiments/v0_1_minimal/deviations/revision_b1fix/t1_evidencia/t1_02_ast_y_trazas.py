"""T1 paso 2: (a) diff de AST sin comentarios; (b) trazas con stubs de los dos bloques cambiados
para B1/B2/B3a en la version vieja y la nueva; (c) lectura estatica de las ramas de B1.
No hay torch en esta maquina: esto NO ejecuta el entrenamiento real.
Uso: python t1_02_ast_y_trazas.py
"""
import ast
import difflib
import re
import sys
import textwrap

BASE = "/mnt/datos/encargos/forja/cawi_v02/repo/experiments/v0_1_minimal/"
OLD = BASE + "deviations/run_cawi_v0min.py.pre_b1fix_175c7df9"
NEW = BASE + "code/run_cawi_v0min.py"

old_src = open(OLD, encoding="utf-8").read()
new_src = open(NEW, encoding="utf-8").read()

# ---------- (a) AST sin comentarios ----------
def unparse_lines(src):
    return ast.unparse(ast.parse(src)).splitlines()

ul_old, ul_new = unparse_lines(old_src), unparse_lines(new_src)
d = list(difflib.unified_diff(ul_old, ul_new, "AST_vieja", "AST_nueva", n=3, lineterm=""))
print("=== (a) diff de AST (sin comentarios) ===")
print("\n".join(d))
hunks = [l for l in d if l.startswith("@@")]
print(f"[n hunks AST = {len(hunks)}]")

# ---------- (b) trazas con stubs ----------
def extract_block(src, start_pat, end_pat, end_inclusive):
    lines = src.splitlines()
    i0 = next(i for i, l in enumerate(lines) if re.search(start_pat, l))
    i1 = next(i for i in range(i0 + 1, len(lines)) if re.search(end_pat, lines[i]))
    sel = lines[i0:(i1 + 1 if end_inclusive else i1)]
    return textwrap.dedent("\n".join(sel))

def blocks(src):
    # bloque 1: tras attach_cawi_lora hasta la linea sync_served_from_master(mode="rtn" if baseline ...)
    a = src.splitlines()
    ia = next(i for i, l in enumerate(a) if "attach_cawi_lora(model, k_blocks" in l)
    b1 = extract_block("\n".join(a[ia + 1:]), r"for w in wrappers\.values\(\):", r'mode="rtn" if baseline == "B1"', True)
    # bloque 2: dentro del bucle de micro-batches, desde 'if baseline in ("B2", "B3a"):' hasta antes de 'batch = make_sft_batch'
    ib = next(i for i, l in enumerate(a) if "Sync BF16 served copy before Fair Cast forward" in l)
    b2 = extract_block("\n".join(a[ib + 1:]), r'if baseline in \("B2", "B3a"\):', r"batch = make_sft_batch", False)
    return b1, b2

class W:
    def __init__(self):
        self.use_served_ste = "SIN_ASIGNAR"
        self.calls = []
    def sync_served_from_master(self, mode="sr", gen=None):
        self.calls.append((mode, "gen" if gen is not None else None))

def trace(b1, b2, baseline, n_micro=3):
    wrappers = {"w0": W(), "w1": W()}
    sr_gen = object()
    ns = {"baseline": baseline, "wrappers": wrappers, "sr_gen": sr_gen}
    exec(b1, ns)
    # el bloque 2 va dentro del bucle de micro-batches
    for _ in range(n_micro):
        exec(b2, ns)
    return {k: (w.use_served_ste, tuple(w.calls)) for k, w in wrappers.items()}

b1_old, b2_old = blocks(old_src)
b1_new, b2_new = blocks(new_src)
print("\n=== bloques extraidos (vieja) ===\n" + b1_old + "\n---\n" + b2_old)
print("\n=== bloques extraidos (nueva) ===\n" + b1_new + "\n---\n" + b2_new)

print("\n=== (b) trazas por baseline ===")
ok_b = True
for bl in ("B2", "B3a", "B1"):
    t_old = trace(b1_old, b2_old, bl)
    t_new = trace(b1_new, b2_new, bl)
    same = t_old == t_new
    print(f"{bl}: identica={same}")
    print(f"   vieja : {t_old['w0']}")
    print(f"   nueva : {t_new['w0']}")
    if bl in ("B2", "B3a") and not same:
        ok_b = False
    if bl == "B1" and same:
        ok_b = False  # el arreglo tiene que cambiar algo en B1
print("RESULTADO (b) trazas:", "OK (B2/B3a identicas, B1 distinta)" if ok_b else "FALLA")

# ---------- (c) lectura estatica: donde se ramifica por baseline en run_adaptive_baseline ----------
print("\n=== (c) condiciones sobre 'baseline' dentro de run_adaptive_baseline (archivo nuevo) ===")
tree = ast.parse(new_src)
fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_adaptive_baseline")
seen = []
for node in ast.walk(fn):
    if isinstance(node, (ast.If, ast.IfExp, ast.While)) or isinstance(node, ast.Assign):
        seg = ast.get_source_segment(new_src, node.test if hasattr(node, "test") else node)
        if seg and "baseline" in seg:
            seen.append((node.lineno, seg.splitlines()[0][:110]))
    if isinstance(node, ast.Call):
        seg = ast.get_source_segment(new_src, node)
        if seg and "baseline" in seg and "write_progress" not in seg and "f\"" not in seg[:6]:
            seen.append((node.lineno, "CALL " + seg.splitlines()[0][:100]))
for ln, s in sorted(set(seen)):
    print(f"  L{ln}: {s}")

print("\n=== llamadas a run_adaptive_baseline (archivo nuevo) ===")
for i, l in enumerate(new_src.splitlines(), 1):
    if "run_adaptive_baseline(" in l:
        print(f"  L{i}: {l.strip()}")
sys.exit(0 if (len(hunks) == 2 and ok_b) else 1)

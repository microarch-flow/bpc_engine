"""Qwen3-8B decoder dataflow, with logical heads and the batch axis omitted."""

from .ffn import swiglu
from .graph import module, node
from .mathml import equation, fn, frac, indexed, mi, mn, mo, product, rms, row, sqrt, sub, sum_over, sup


CONFIG_URL = "https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json"
IMPLEMENTATION_URL = (
    "https://github.com/huggingface/transformers/blob/v4.51.3/"
    "src/transformers/models/qwen3/modeling_qwen3.py"
)


def _overview(arch):
    hidden = arch["hidden_size"]
    vocab = arch["vocab_size"]
    depth = arch["layers"]
    width = f"[T, {hidden}]"
    kv_shape = f"{depth} × 2 × [{{}}, {arch['kv_heads']}, {arch['head_dim']}]"
    lookup, stack, head = "输入嵌入", "逐层解码", "词表投影"
    nodes = [
        node("ids", "ids", "input", "本次输入的 token ID。省略 batch 轴，T 是一次前向处理的位置数。", shape="[T]", stage=lookup),
        node("we", "E", "weight", "输入嵌入表，每个 token ID 对应一行。", shape=f"[{vocab}, {hidden}]", stage=lookup),
        node("lookup", "Embedding", "op", "使用 token ID 读取对应的嵌入行。", categories=("index",), stage=lookup,
             formula=equation(indexed("X₀", "t", "d"), indexed("E", indexed("ids", "t"), "d"))),
        node("x0", "X₀", "tensor", "第一层 decoder 的输入。", shape=width, stage=lookup),
        node("position", "p", "input", "每个本次 token 在序列中的绝对位置。连续追加时 pₜ = L − T + t。", shape="[T]", stage=stack),
        node("coefs", "位置系数", "op", "由绝对位置生成 RoPE 系数，所有 decoder 层共享。每个位置有 64 组独立角度，基数为 10⁶。",
             categories=("elementwise",), stage=stack,
             formula=equation(indexed("θ", "t", "j"), product(indexed("p", "t"), sup(mn(10**6), frac(row(mo("−"), mn(2), mi("j")), mn(arch["head_dim"]))))) +
                     equation(indexed("c", "t", "j"), fn("cos", indexed("θ", "t", "j"))) +
                     equation(indexed("s", "t", "j"), fn("sin", indexed("θ", "t", "j")))),
        node("cs", "cos, sin", "tensor", "按每对特征计数。参考实现广播并重复系数以匹配整个 head 维度。", shape=f"2 × [T, {arch['head_dim'] // 2}]", stage=stack),
        node("old_cache", "KV₋", "cache", "先前 token 在各层留下的 K/V。每层单独保存一对缓存，首次预填充时旧长度为零。", shape=kv_shape.format("L−T"), stage=stack),
        node("mask", "M", "input", "每个查询位置可读取的历史位置，包含因果约束与可选的 padding 约束。", shape="[T, L]", stage=stack),
        node("blocks", f"Decoder × {depth}", "op", f"依次执行第 0 至 {depth-1} 层。各层使用各自的权重和 K/V 缓存，复用本次位置系数。点开可查看一层。",
             target="block", stage=stack,
             formula=equation(sub("X", row(mi("i"), mo("+"), mn(1))), fn(sub("Block", "i"), sub("X", "i"), "M", sub("KV₋", "i"), "c", "s"))),
        node("new_cache", "KV", "cache", "全部 decoder 层已各自追加本次 K/V。下一步的同一层可继续读写对应缓存。", shape=kv_shape.format("L"), stage=stack),
        node("xn", f"X{depth}", "tensor", f"第 {depth-1} 层第二条残差连接的输出。", shape=width, show_shape=False, stage=stack),
        node("gn", "γf", "weight", "模型末端 RMSNorm 的逐特征缩放权重。", shape=f"[{hidden}]", stage=head),
        node("final_norm", "末端 RMSNorm", "op", "对每个 token 的隐藏特征独立做 RMSNorm，ε = 10⁻⁶。", categories=("reduction", "elementwise"),
             formula=rms(f"X{depth}", "N", "γf", hidden), stage=head),
        node("n", "N", "tensor", "最终的归一化隐状态。", shape=width, show_shape=False, stage=head),
        node("wlm", "Wlm", "weight", "独立的 LM head 参数。图中的权重按右乘矩阵表示，检查点按 [out, in] 保存。", shape=f"[{hidden}, {vocab}]", stage=head),
        node("lm", "LM head", "op", "将所选位置的隐藏向量投影到整个词表。图示为获取全部 T 个位置的 logits，单步 decode 的 T 为 1。",
             categories=("dense",), formula=equation("Z", product("N", "Wlm")), stage=head),
        node("logits", "Z", "output", "每个位置的词表 logits，后续采样从目标位置选取下一个 token。", shape=f"[T, {vocab}]", stage=head),
    ]
    edges = [
        ("ids", "lookup"), ("we", "lookup"), ("lookup", "x0"), ("x0", "blocks"),
        ("position", "coefs"), ("coefs", "cs"), ("cs", "blocks"), ("old_cache", "blocks"), ("mask", "blocks"), ("blocks", "xn"), ("blocks", "new_cache"),
        ("xn", "final_norm"), ("gn", "final_norm"), ("final_norm", "n"),
        ("n", "lm"), ("wlm", "lm"), ("lm", "logits"),
    ]
    return module("overview", "模型总览", f"从输入 ID 到词表 logits。{depth} 个 decoder 块均使用全上下文因果 GQA 和稠密 SwiGLU。", nodes, edges)


def _block(arch):
    hidden = arch["hidden_size"]
    width = f"[T, {hidden}]"
    kv_shape = f"2 × [{{}}, {arch['kv_heads']}, {arch['head_dim']}]"
    att, ffn = "注意力与第一条残差", "前馈与第二条残差"
    nodes = [
        node("x", "X", "input", "本层入口隐状态，同时进入输入归一化与第一条残差连接。", shape=width, stage=att),
        node("g1", "γ₁", "weight", "本层输入 RMSNorm 权重，沿 token 轴广播。", shape=f"[{hidden}]", stage=att),
        node("norm1", "输入 RMSNorm", "op", "每个 token 沿隐藏特征轴计算均方，ε = 10⁻⁶。", categories=("reduction", "elementwise"),
             formula=rms("X", "A", "γ₁", hidden), stage=att),
        node("a", "A", "tensor", "送入本层 Q、K 和 V 三个投影。", shape=width, show_shape=False, stage=att),
        node("cache_in", "KV₋", "cache", "本层先前各位置的 K 与 V，进入 GQA 可分别追踪。", shape=kv_shape.format("L−T"), stage=att),
        node("cs", "cos, sin", "input", "来自模型级位置编码，同一位置的各层和各头复用系数。", shape=f"2 × [T, {arch['head_dim']//2}]", stage=att),
        node("mask", "M", "input", "所有查询头共享的位置可见性。", shape="[T, L]", stage=att),
        node("attention", "GQA", "op", "读取当前归一化输入、位置系数、掩码及本层历史 K/V，更新缓存并计算注意力输出。",
             target="gqa", stage=att, formula=equation("O", fn("GQA", "A", sub("KV", "past"), "M", "cos", "sin"))),
        node("cache_out", "KV", "cache", "本层缓存追加当前 K/V 后的逻辑状态，供后续 token 使用。", shape=kv_shape.format("L"), stage=att),
        node("o", "O", "tensor", "已完成注意力输出投影，可与输入残差逐元素相加。", shape=width, show_shape=False, stage=att),
        node("add1", "残差相加", "op", "将注意力输出加回本层输入。", categories=("elementwise",), formula=equation("R", row("X", mo("+"), "O")), stage=att),
        node("r", "R", "tensor", "同时供第二个 RMSNorm 与第二条残差连接使用。", shape=width, show_shape=False, stage=ffn),
        node("g2", "γ₂", "weight", "本层前馈输入 RMSNorm 权重，独立于 γ₁。", shape=f"[{hidden}]", stage=ffn),
        node("norm2", "FFN 前 RMSNorm", "op", "先归一化第一次残差相加的结果，再进入 SwiGLU。", categories=("reduction", "elementwise"),
             formula=rms("R", "F", "γ₂", hidden), stage=ffn),
        node("f", "F", "tensor", "门控投影与上投影共享的输入。", shape=width, show_shape=False, stage=ffn),
        node("ffn", "SwiGLU", "op", "门控、上投影和下投影的权重均属于本层。", target="ffn", stage=ffn,
             formula=equation("U", fn("FFN", "F"))),
        node("u", "U", "tensor", "稠密 FFN 的下投影输出。", shape=width, show_shape=False, stage=ffn),
        node("add2", "残差相加", "op", "将 FFN 输出加回 R，传给下一 decoder 块或末端 RMSNorm。", categories=("elementwise",),
             formula=equation("Y", row("R", mo("+"), "U")), stage=ffn),
        node("y", "Y", "output", "本层输出。", shape=width, show_shape=False, stage=ffn),
    ]
    edges = [
        ("x", "norm1"), ("g1", "norm1"), ("norm1", "a"), ("a", "attention"), ("cache_in", "attention"), ("cs", "attention"), ("mask", "attention"), ("attention", "cache_out"), ("attention", "o"),
        ("x", "add1"), ("o", "add1"), ("add1", "r"), ("g2", "norm2"), ("r", "norm2"),
        ("norm2", "f"), ("f", "ffn"), ("ffn", "u"), ("r", "add2"), ("u", "add2"), ("add2", "y"),
    ]
    return module("block", "Decoder Block", "一个 decoder 块包含两次预归一化与两条残差连接。GQA 细图展示位置、掩码和本层缓存。", nodes, edges)


def _gqa(arch):
    h, nq, nk, d = (arch[k] for k in ("hidden_size", "query_heads", "kv_heads", "head_dim"))
    group = nq // nk
    proj, phase, store, att, out = "Q/K/V 投影", "逐头归一化与旋转", "本层 KV 缓存", "分组因果注意力", "多头输出"
    nodes = [node("x", "X", "input", "上游 decoder 输入 RMSNorm 的结果。T 是本次位置数，L 是加入本次位置后的历史总长度。", shape=f"[T, {h}]", stage=proj)]
    edges = []
    for symbol, nheads in (("Q", nq), ("K", nk), ("V", nk)):
        key = symbol.lower()
        output = f"{symbol}₀" if key != "v" else "V₊"
        nodes.extend([
            node("w"+key, "W"+key, "weight", "矩阵按右乘形状标注。输出列以完整注意力头为单位分组。", shape=f"[{h}, {nheads*d}]", stage=proj),
            node("proj_"+key, symbol+" 投影", "op", f"每个 token 投影后，将输出列重组为 {nheads} 个 {d} 维头。无投影 bias。",
                 categories=("dense", "layout"), formula=equation(output, fn("reshape", product("X", "W"+key), row(mi("T"), mo(","), mn(nheads), mo(","), mn(d)))), stage=proj),
            node(key+"0", output, "tensor", f"本次 {symbol} 的逐头投影。"+("可直接写入 V 缓存。" if key == "v" else "随后沿每个头的特征轴做 RMSNorm。"),
                 shape=f"[T, {nheads}, {d}]", stage=proj),
        ])
        edges.extend([("x", "proj_"+key), ("w"+key, "proj_"+key), ("proj_"+key, key+"0")])
    nodes.append(node("cs", "cos, sin", "input", f"来自模型级 RoPE 生成。每个绝对位置有 {d//2} 对系数，沿头广播。", shape=f"2 × [T, {d//2}]", stage=phase))
    # rotate_half pairs the first and second half of each head, keeping the Qwen checkpoint's coordinate order.
    a, b, c, s = (mi(name) for name in ("a", "b", "c", "s"))
    rope_formula = equation("u", row(product(a, c), mo("−"), product(b, s))) + equation("v", row(product(a, s), mo("+"), product(b, c)))
    for symbol, nheads in (("Q", nq), ("K", nk)):
        key = symbol.lower()
        rotated = "Q" if key == "q" else "K₊"
        gamma = "γ"+key
        normalized = symbol+"n"
        nodes.extend([
            node("g"+key, gamma, "weight", f"每层的 {symbol} 归一化缩放向量，所有 {nheads} 个 {symbol} 头复用同一向量。", shape=f"[{d}]", stage=phase),
            node("norm_"+key, symbol+" RMSNorm", "op", f"固定一个 token 和一个头，独立归约该头的 {d} 个特征。Q 与 K 使用独立的 γ，ε = 10⁻⁶。公式对一个头的特征行成立。",
                 categories=("reduction", "elementwise"), formula=rms(symbol+"₀", normalized, gamma, d), stage=phase),
            node(key+"n", normalized, "tensor", "每头沿末轴归一化后的结果，所有位置仍分别保留。", shape=f"[T, {nheads}, {d}]", show_shape=False, stage=phase),
            node("rope_"+key, symbol+" RoPE", "op", f"对每个位置与每个头，取 a=x[j]、b=x[j+{d//2}]，c、s 为该位置第 j 组余弦和正弦。将 u、v 分别写回第 j 和 j+{d//2} 维。0 ≤ j < {d//2}。",
                 categories=("elementwise", "layout"), formula=rope_formula, stage=phase),
            node(key, rotated, "tensor", "旋转后的 "+symbol+("，在本步中参与打分。" if key == "q" else "，追加到本层 K 缓存。"),
                 shape=f"[T, {nheads}, {d}]", show_shape=False, stage=phase),
        ])
        edges.extend([(key+"0", "norm_"+key), ("g"+key, "norm_"+key), ("norm_"+key, key+"n"),
                      (key+"n", "rope_"+key), ("cs", "rope_"+key), ("rope_"+key, key)])
    for symbol, current in (("K", "k"), ("V", "v0")):
        key = symbol.lower()
        nodes.extend([
            node(key+"prev", symbol+"₋", "cache", f"本层先前 {symbol} 的逻辑缓存。首次 prefill 的旧缓存长度为 0。", shape=f"[L−T, {nk}, {d}]", stage=store),
            node("write_"+key, "追加 "+symbol, "op", f"把 T 行新 {symbol} 写入对应逻辑位置。连续或分页缓存可以只更新新增槽位。", categories=("cachewrite",),
                 formula=equation(symbol, fn("concat", symbol+"₋", symbol+"₊")), stage=store),
            node(key+"cache", symbol, "cache", f"按 {nk} 个 KV 头保存。每个 KV 头的数据供 {group} 个连续 Q 头读取，跨生成步保留。", shape=f"[L, {nk}, {d}]", stage=store),
        ])
        edges.extend([(current, "write_"+key), (key+"prev", "write_"+key), ("write_"+key, key+"cache")])
    group_index = equation(fn("g", "h"), row(mo("⌊"), frac("h", group), mo("⌋")))
    score = equation(indexed("S", "h", "t", "l"), sum_over("j", 0, d-1, product(indexed("Q", "t", "h", "j"), indexed("K", "l", fn("g", "h"), "j"))))
    nodes.extend([
        node("score", "QK 点积", "op", f"第 h 个 Q 头读取第 ⌊h/{group}⌋ 个 K 头。以头号从 0 开始，Q 头 0–{group-1} 共用 K 头 0。缓存和分组内核可以一直保持 {nk} 个 KV 头。",
             categories=("dense",), formula=group_index + score, stage=att),
        node("s", "S", "tensor", "每个查询头、当前 token 与历史位置的原始分数。图中给出逻辑形状，融合内核可以分块消费。", shape=f"[{nq}, T, L]", stage=att),
        node("mask", "M", "input", "根据绝对位置和 padding 等可见条件生成。可见位置取 0，其他位置取 −∞，沿所有头广播。", shape="[T, L]", stage=att),
        node("softmax", "掩码 + Softmax", "op", f"每个查询头独立将分数除以 √{d}，加因果掩码，再沿 L 个历史位置归一化。", categories=("reduction", "elementwise"),
             formula=equation(indexed("z", "l"), row(frac(indexed("S", "h", "t", "l"), sqrt(d)), mo("+"), indexed("M", "t", "l"))) +
                     equation(indexed("P", "h", "t", "l"), frac(fn("exp", indexed("z", "l")), sum_over("k", 0, row("L", mo("−"), mn(1)), fn("exp", indexed("z", "k"))))), stage=att),
        node("p", "P", "tensor", "对于同一查询位置，每个查询头都有自己的注意力概率分布。", shape=f"[{nq}, T, L]", show_shape=False, stage=att),
        node("weighted", "聚合 V", "op", "按与 K 相同的头映射读取 V。每个 Q 头用自己的概率加权求和，因此输出仍保留全部 Q 头。",
             categories=("dense",), formula=group_index + equation(indexed("O", "t", "h", "j"), sum_over("l", 0, row("L", mo("−"), mn(1)), product(indexed("P", "h", "t", "l"), indexed("V", "l", fn("g", "h"), "j")))), stage=att),
        node("o", "O", "tensor", "全部查询头的加权结果。保留每个头的特征轴。", shape=f"[T, {nq}, {d}]", stage=att),
        node("wo", "Wo", "weight", "输出投影权重。按头分片时，每个设备可读取对应的权重行，局部投影结果需要求和。", shape=f"[{nq*d}, {h}]", stage=out),
        node("out_proj", "输出投影", "op", "将头轴与特征轴合并，按隐藏维度投影，再返回 decoder 的第一条残差连接。",
             categories=("dense", "layout"), formula=equation("Y", product(fn("reshape", "O", row(mi("T"), mo(","), mn(nq*d))), "Wo")), stage=out),
        node("y", "Y", "output", "本层 GQA 的输出，后续和进入本层的隐状态逐元素相加。", shape=f"[T, {h}]", stage=out),
    ])
    edges.extend([("q", "score"), ("kcache", "score"), ("score", "s"), ("s", "softmax"), ("mask", "softmax"),
                  ("softmax", "p"), ("p", "weighted"), ("vcache", "weighted"), ("weighted", "o"),
                  ("o", "out_proj"), ("wo", "out_proj"), ("out_proj", "y")])
    summary = (f"{nq} 个 Q 头分为 {nk} 组，每 {group} 个 Q 头共享一对 K/V 头，头宽 {d}。"
               f"按 KV 头分片到 {nk} 颗 NPU 时，每颗可以就近保存 1 个 KV 头、计算 {group} 个 Q 头。")
    return module("gqa", "分组查询注意力 · GQA", summary, nodes, edges)


def build(arch: dict) -> dict:
    """Build Qwen3-8B's graph from the architecture fields of the BPC profile."""
    return {
        "modules": [
            _overview(arch), _block(arch), _gqa(arch),
            swiglu("ffn", "稠密前馈 · SwiGLU", arch["hidden_size"], arch["intermediate_size"]),
        ],
        "sources": [
            {"label": "Qwen3-8B 官方配置", "url": CONFIG_URL},
            {"label": "Transformers · Qwen3 参考实现（v4.51.3）", "url": IMPLEMENTATION_URL},
        ],
    }

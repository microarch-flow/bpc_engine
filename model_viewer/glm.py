"""GLM-5.2 backbone and its two mathematical realizations of sparse MLA."""

from . import mathml as m
from .ffn import swiglu
from .graph import module, node


CONFIG = "https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json"
IMPLEMENTATION = ("https://github.com/huggingface/transformers/blob/v5.12.0/"
                  "src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py")
SOURCES = [
    {"label": "GLM-5.2 官方配置 · 每层类型、维度、路由与 RoPE", "url": CONFIG},
    {"label": "GLM-5.2 官方说明 · IndexShare 与 MTP", "url": "https://huggingface.co/blog/zai-org/glm-52-blog"},
    {"label": "Transformers v5.12.0 · 索引器、MLA、MoE 与 Decoder 实现", "url": IMPLEMENTATION},
    {"label": "IndexCache 论文 · 官方 IndexShare 说明所引的跨层索引复用方法", "url": "https://arxiv.org/abs/2603.12201"},
]


def _v(name):
    """Mathematical identifier, optionally followed by a descriptive subscript."""
    base, sep, suffix = name.partition("_")
    return m.sub(m.mi(base), m.mi(suffix)) if sep else m.mi(base)


def _mat(out, left, right):
    return m.equation(_v(out), m.product(_v(left), _v(right)))


def _call(out, name, *inputs):
    return m.equation(_v(out), m.fn(name, *(_v(item) for item in inputs)))


def _add(out, left, right):
    return m.equation(_v(out), m.row(_v(left), m.mo("+"), _v(right)))


def _shape(*dims):
    return "[" + ", ".join(map(str, dims)) + "]"


class _Diagram:
    def __init__(self, key, title, summary):
        self.key, self.title, self.summary = key, title, summary
        self.nodes, self.edges = [], []

    def tensor(self, key, label, shape, detail, kind="tensor", *, stage="", show=True, target=""):
        self.nodes.append(node(key, label, kind, detail, shape=shape, title=label,
                               stage=stage, target=target, show_shape=show))

    def op(self, key, label, inputs, outputs, detail, *, cats=(), formula="", stage="", target=""):
        self.nodes.append(node(key, label, "op", detail, categories=cats, formula=formula,
                               stage=stage, target=target))
        self.edges.extend([[src, key] for src in inputs.split()])
        self.edges.extend([[key, dst] for dst in outputs.split()])

    def finish(self):
        return module(self.key, self.title, self.summary, self.nodes, self.edges)


def _overview(a):
    h, v, n = a["hidden_size"], a["vocab_size"], a["layers"]
    g = _Diagram("overview", "模型总览", "一次前向从输入词元走到词表 logits。图中层号从 0 开始，省略 batch 轴。T 是本次送入的词元数，L 是计入本次输入后的历史长度。")
    t, op = g.tensor, g.op
    t("ids", "Token ID", "[T]", "每个整数是一个词表下标。", "input")
    t("embed_w", "E", _shape(v, h), "输入词嵌入表，每行对应一个 token。", "weight")
    op("embed", "词嵌入查表", "ids embed_w", "x0", "按 token ID 取出嵌入表的对应行。", cats=("index",), formula=_call("H_0", "Gather", "E", "ids"))
    t("x0", "H₀", _shape("T", h), "第 0 层的输入。")
    op("dense", "层 0–2 · 稠密 FFN", "x0", "x3", "三个 Decoder Layer 依次执行。三层各自运行完整 DSA 索引器，然后执行稠密 SwiGLU。", target="layer-dense")
    t("x3", "H₃", _shape("T", h), "第 2 层第二次残差相加后的输出，送给第 3 层。", show=False)
    op("sparse", "层 3–77 · MoE", "x3", "xn", "75 层依次执行，每层包含自己的 MLA 和 MoE。完整索引器位于 6、10、…、74 层，其余复用最近完整层给出的索引。", target="layer-moe")
    t("xn", "H₇₈", _shape("T", h), f"{n} 层 Decoder 之后的隐藏状态。", show=False)
    t("gamma", "γ", _shape(h), "最终 RMSNorm 的可训练缩放系数。", "weight")
    op("norm", "最终 RMSNorm", "xn gamma", "xf", "在每个 token 的隐藏轴上计算均方，ε 取 checkpoint 的 10⁻⁵。", cats=("reduction", "elementwise"), formula=m.rms("H", "X", "γ", h, eps_power=-5))
    t("xf", "X", _shape("T", h), "传给词表投影的归一化结果。", show=False)
    t("lm_w", "Wlm", _shape(h, v), "逻辑右乘方向。输出头和输入嵌入使用独立权重。", "weight")
    op("lm", "词表投影", "xf lm_w", "logits", "将每个待预测位置的隐藏状态投到词表。通常 decode 只读取最后一个位置。", cats=("dense",), formula=_mat("Z", "X", "W_lm"))
    t("logits", "Logits", _shape("T", v), "每个位置的未归一化词表分数。采样策略位于模型前向之外。此图为普通自回归主干，独立 MTP 草稿层用于可选推测解码。", "output")
    return g.finish()


def _layer(a, moe):
    h = a["hidden_size"]
    suffix = "moe" if moe else "dense"
    label = "MoE" if moe else "稠密 SwiGLU"
    g = _Diagram("layer-" + suffix, "Decoder · " + label,
                 "一个 Decoder Layer 有两条残差连接。第一次加回注意力之前的输入，第二次加回 FFN 之前的输入。不同层的注意力、归一化和 FFN 各有自己的权重。")
    t, op, sh = g.tensor, g.op, _shape("T", h)
    t("h", "H", sh, "本层上游 Decoder 输出，或第 0 层的词嵌入。", "input")
    t("ga", "γa", _shape(h), "注意力之前的 RMSNorm 权重。", "weight")
    op("an", "输入 RMSNorm", "h ga", "x", "对每行隐藏特征归约，ε = 10⁻⁵。", cats=("reduction","elementwise"), formula=m.rms("H","X","γa",h,eps_power=-5))
    t("x", "X", sh, "同一 X 送往主 MLA 的 Q、KV 投影。完整索引器层还用它生成索引 Key 与头权重。", show=False)
    op("attn", "稀疏 MLA", "x", "y", "当前示例采用 Shared 层，从最近 Full 层接收索引；MoE 层中的 Full 层可从 IndexShare 查看。" if moe else "前三层各自运行完整 DSA 索引器。点入查看从本层 Q/KV、位置索引到注意力输出的完整路径。", target="mla-shared" if moe else "mla")
    t("y", "Y", sh, "注意力输出投影的结果。", show=False)
    op("add1", "第一次残差加", "h y", "r", "对同一 token、同一隐藏特征逐元素相加。", cats=("elementwise",), formula=_add("R","H","Y"))
    t("r", "R", sh, "作为 FFN 的归一化输入，同时保留给第二次残差加。", show=False)
    t("gf", "γf", _shape(h), "FFN 之前的 RMSNorm 权重。", "weight")
    op("fn", "FFN 前 RMSNorm", "r gf", "f", "沿隐藏特征轴归一化，ε = 10⁻⁵。", cats=("reduction","elementwise"), formula=m.rms("R","F","γf",h,eps_power=-5))
    t("f", "F", sh, "FFN 子层输入。", show=False)
    op("ffn", label, "f", "u", "每个 token 路由到 8 个专家，并经过 1 个共享专家。" if moe else "各 token 使用同一个三投影 SwiGLU。", target="moe" if moe else "ffn-dense")
    t("u", "U", sh, "FFN 子层输出。", show=False)
    op("add2", "第二次残差加", "r u", "out", "将 FFN 结果与第一次残差加的输出相加。", cats=("elementwise",), formula=_add("H_out","R","U"))
    t("out", "Hout", sh, "下一层的隐藏状态。", "output", show=False)
    return g.finish()


def _mla(a, shared=False):
    h, nh = a["hidden_size"], a["query_heads"]
    qd, dc, dn, dr, dv = (a[k] for k in ("q_lora_rank","kv_lora_rank","qk_nope_head_dim","qk_rope_head_dim","value_head_dim"))
    scope = ("Shared 层读取最近 Full 层的 J，本层重新计算 Q、KV 与注意力。"
             if shared else "Full 层从 X 和 cq 生成 J。Shared 层复用最近 Full 层的 J。")
    g = _Diagram("mla-shared" if shared else "mla", "MLA 主图 · " + ("Shared 层" if shared else "Full 层"),
                 scope + "从 Q/KV 分支一路追到打分、Softmax、latent 聚合和输出。主图采用矩阵吸收路径；显式路径可在分头输出 O 处打开。")
    t, op = g.tensor, g.op
    t("x","X",_shape("T",h),"本层 Input RMSNorm 的输出。","input")
    t("cos","cos, sin",_shape("T",dr//2)+" 各一份","由绝对位置和 32 种频率生成，Q、K 在该层读取相同的系数。","constant",target="rope")
    t("wqa","Wqa",_shape(h,qd),"把隐藏状态投到 Q latent 空间。","weight",stage="Q 投影")
    op("down","Q 下投影","x wqa","q0","对每个 token 独立投影。",cats=("dense",),formula=_mat("q_0","X","W_qa"),stage="Q 投影")
    t("q0","q₀",_shape("T",qd),"归一化前的 Q latent。",stage="Q 投影")
    t("gq","γq",_shape(qd),"Q latent 逐特征缩放权重。","weight",stage="Q 投影")
    op("normq","Q RMSNorm","q0 gq","cq","对整行 2048 个特征求均方。v5.12.0 参考实现中，内部 RMSNorm 沿用类默认 ε = 10⁻⁶。",cats=("reduction","elementwise"),formula=m.rms("q₀","cq","γq",qd),stage="Q 投影")
    t("cq","cq",_shape("T",qd),"归一化的 Q latent。Full 层还将同一张量送往 DSA 索引器。",stage="Q 投影",show=False)
    t("wqb","Wqb",_shape(qd,nh*(dn+dr)),"按头组织输出列。每头先有内容分量，后有位置分量。","weight",stage="Q 投影")
    op("up","Q 上投影与拆头","cq wqb","qc qr0","投影后按 64 个头重排。每头前 192 维走内容分支，后 64 维进入位置旋转。",cats=("dense","layout"),formula=_mat("q","c_q","W_qb"),stage="Q 投影")
    t("qc","qc",_shape("T",nh,dn),"Q 的内容分量，直接供打分路径使用。",stage="Q 投影")
    t("qr0","qr₀",_shape("T",nh,dr),"每个查询头待旋转的 64 维位置分量。",stage="Q 投影")
    op("ropeq","Q RoPE","qr0 cos","qr","每个头分别旋转其位置分量。",cats=("elementwise","layout"),formula=_call("q_r","RoPE","q_r0","p"),stage="Q 投影",target="rope")
    t("qr","qr",_shape("T",nh,dr),"旋转后的每头位置查询。",stage="Q 投影",show=False)
    t("wkv","Wkva",_shape(h,dc+dr),"一次投影产生共享 latent 与位置 Key。","weight",stage="KV 投影与缓存")
    op("kvproj","KV 投影与切片","x wkv","c0 kr0","沿末轴将投影结果划为前 512 维和后 64 维。",cats=("dense","layout"),formula=_mat("z","X","W_kva"),stage="KV 投影与缓存")
    t("c0","c₀",_shape("T",dc),"每个 token 一份，归一化前的 KV latent。",stage="KV 投影与缓存")
    t("kr0","kr₀",_shape("T",dr),"共享位置 Key 的输入，不经过 KV RMSNorm。",stage="KV 投影与缓存")
    t("gkv","γkv",_shape(dc),"KV latent 的缩放权重。","weight",stage="KV 投影与缓存")
    op("normkv","KV RMSNorm","c0 gkv","cnew","只在 512 维 latent 中归约。内部 ε = 10⁻⁶ 对应 Transformers v5.12.0 的算子默认值。",cats=("reduction","elementwise"),formula=m.rms("c₀","c₊","γkv",dc),stage="KV 投影与缓存")
    t("cnew","c₊",_shape("T",dc),"当前 token 的归一化 latent。",stage="KV 投影与缓存",show=False)
    op("ropek","K RoPE","kr0 cos","krnew","每个位置只生成一份共享位置 Key。",cats=("elementwise","layout"),formula=_call("k_r","RoPE","k_r0","p"),stage="KV 投影与缓存",target="rope")
    t("krnew","kr₊",_shape("T",dr),"需要写入本层缓存的位置 Key。",stage="KV 投影与缓存",show=False)
    t("past","C₋, Kr₋",f"[L−T, {dc}] / [L−T, {dr}]","本层前序位置的两段缓存，首次 prefill 可以为空。","cache",stage="KV 投影与缓存")
    op("append","追加历史缓存","past cnew krnew","c kr","沿序列轴各自追加新行。两段共享逻辑位置；物理实现可以分页或原位写入。",cats=("cachewrite","layout"),formula=_call("C","concat","C_prev","c_new")+_call("K_r","concat","K_prev","k_new"),stage="KV 投影与缓存")
    t("c","C",_shape("L",dc),"本层所有头共享的 latent 缓存。内容 Key 和 Value 两路都依赖 C。","cache",stage="KV 投影与缓存")
    t("kr","Kr",_shape("L",dr),"本层所有头共享的位置 Key 缓存，仅参与打分。","cache",stage="KV 投影与缓存")
    t("visible","M","[T, L]","提供每个查询对历史位置的因果与有效性约束。可由位置和 padding 规则即时生成。","input",stage="DSA 索引")
    if shared:
        t("j","J","[T, K]","上一 Full 层为当前各查询计算的位置索引。这里不产生新的索引 Key，也不更新索引缓存。本层仍更新自己的主 MLA 缓存。","input",target="indexshare",stage="DSA 索引")
    else:
        t("ipast","I₋",_shape("L−T",a["index_head_dim"]),"此 Full 层历史位置的索引 Key。索引器会追加本步 Key，并评估候选位置。它独立于主 MLA 的 C 与 Kr。","cache",stage="DSA 索引")
        op("indexer","完整索引器","x cq cos ipast visible","j inew","追加本步索引 Key。读取 X、归一化的 cq、位置系数和更新后的索引历史，应用可见性掩码后按排名选位置。",target="dsa",stage="DSA 索引")
        t("inew","I",_shape("L",a["index_head_dim"]),"保存这次更新后的索引缓存，供本 Full 层下次解码读取。共享层只取得 J。","cache",stage="DSA 索引")
        t("j","J","[T, K]","各查询的历史位置索引；同一行 J 在 64 个主注意力头之间共享。最多 2048 个有效项，可被后续 Shared 层复用。",target="indexshare",stage="DSA 索引")
    scoring = "稀疏注意力"
    t("wk","Wk",_shape(nh,dc,dn),"每头 K 投影权重的逻辑切片，与下方 Wv 同源于 KV 上投影权重。","weight",stage=scoring)
    op("absorb","吸收 K 投影","qc wk","qa","把每头当前 Q 的 192 维内容分量投到 512 维 latent 空间。",cats=("dense",),formula=m.equation(_v("q′_h"),m.product(_v("q_c,h"),m.sup(_v("W_k,h"),m.mi("⊤")))),stage=scoring)
    t("qa","q′",_shape("T",nh,dc),"该内容查询可直接与缓存 C 的选中行点积。",stage=scoring)
    op("attn","选中位置打分","qa qr c kr j","s","按 J 读取共享缓存。对每一选中位置，各头分别做 512 维内容点积与 64 维位置点积，再将两项相加。",cats=("index","dense","elementwise"),formula=m.equation(_v("S_h"),m.row(m.product(_v("q′_h"),m.sup(_v("C_J"),m.mi("⊤"))),m.mo("+"),m.product(_v("q_r,h"),m.sup(_v("Kr_J"),m.mi("⊤"))))),stage=scoring,target="absorbed")
    t("s","S",_shape("T",nh,"K"),"主 MLA 注意力分数。DSA 排名不直接进入 Softmax。",stage=scoring)
    op("gmask","选中槽位掩码","visible j","mask","按同一 J 读取每个候选的可见性；实现也可以直接判断合法位置而不生成掩码张量。",cats=("index",),formula=_call("M_J","Gather","M","J"),stage=scoring)
    t("mask","Mⱼ","[T, K]","每个选中槽位的因果与有效性掩码。可见位置为 0，被屏蔽位置为负无穷。",stage=scoring)
    op("norm","掩码与 Softmax","s mask","p","除以 16，再加掩码，沿每个查询的选中位置归一化。缩放来自原始每头宽度 256。",cats=("elementwise","reduction"),formula=m.equation("P",m.fn(m.sub("softmax","K"),m.row(m.frac("S",16),m.mo("+"),_v("M_J")))),stage=scoring)
    t("p","P",_shape("T",nh,"K"),"每个头、每个查询沿候选位置的概率。",show=False,stage=scoring)
    op("aggregate","加权聚合 latent","p c j","u","按同一组 J 读取 C，再用 P 加权求和。位置 Key 只用于上游打分，不进入此处的 Value。",cats=("index","dense"),formula=_mat("U_h","P_h","C_J"),stage=scoring)
    t("u","U",_shape("T",nh,dc),"每个查询头的 512 维聚合结果。",stage=scoring)
    t("wv","Wv",_shape(nh,dc,dv),"每头 V 投影权重的逻辑切片。","weight",stage=scoring)
    op("vup","V 上投影","u wv","o","从聚合后的 latent 得到 256 维头输出。",cats=("dense",),formula=_mat("O_h","U_h","W_v,h"),stage=scoring)
    t("o","O",_shape("T",nh,dv),"分头结果。点入可对照先展开历史 K/V 再聚合的等价路径。",target="explicit",stage="输出投影")
    t("wo","Wo",_shape(nh*dv,h),"所有头输出到隐藏空间的逻辑权重。","weight",stage="输出投影")
    op("outproj","合并头与输出投影","o wo","y","将 64 个 256 维头合并为 16384 维后右乘 Wo。",cats=("dense","layout"),formula=m.equation(_v("Y"),m.product(m.fn("reshape",_v("O")),_v("W_o"))),stage="输出投影")
    t("y","Y",_shape("T",h),"送往当前 Decoder 的第一次残差加。","output",stage="输出投影")
    return g.finish()


def _attn(a, absorbed):
    nh, dc, dn, dr, dv = (a[k] for k in ("query_heads","kv_lora_rank","qk_nope_head_dim","qk_rope_head_dim","value_head_dim"))
    key = "absorbed" if absorbed else "explicit"
    g = _Diagram(key, "注意力 · " + ("矩阵吸收" if absorbed else "显式展开"),
                 ("读取各查询的选中位置，在压缩空间中打分和聚合。物理内核可以直接遍历索引，图中的 Gather 表示逻辑依赖。"
                  if absorbed else "此视图先展开每头 K、V，对同一组 J 和因果位置执行注意力。Transformers eager 路径用稀疏掩码表达选择，可能计算整行 L 个分数，并可缓存展开后的 K、V。两条路径择一执行。"))
    t, op = g.tensor, g.op
    t("qc","qc",_shape("T",nh,dn),"本层每头的内容 Query。","input")
    t("qr","qr",_shape("T",nh,dr),"本层每头旋转后的位置 Query。","input")
    t("c","C",_shape("L",dc),"共享的归一化 latent，含本步写入的行。","cache")
    t("kr","Kr",_shape("L",dr),"共享的位置 Key，含本步写入的行。","cache")
    t("j","J","[T, K]","各查询选择的历史位置。K=min(2048,L)，只有满足因果与有效性掩码的位置参与归一化。","input",target="indexshare")
    t("wk","Wk",_shape(nh,dc,dn),"每头 K 投影切片。从同一个 KV 上投影矩阵的输出列中取出，图示为逻辑右乘布局。","weight")
    t("wv","Wv",_shape(nh,dc,dv),"同一 KV 上投影矩阵中各头的 V 权重切片。","weight")
    if absorbed:
        op("gather","选择 KV","c kr j","cs ks","按 J 为每个查询读取主 MLA 缓存。这里的 J 和两个缓存都没有头轴。",cats=("index",),formula=_call("C_J","Gather","C","J")+_call("R_J","Gather","K_r","J"))
        t("cs","Cⱼ",_shape("T","K",dc),"选中的共享 latent，同时被内容打分与 Value 聚合读取。")
        t("ks","Rⱼ",_shape("T","K",dr),"选中的位置 Key，仅作用于打分。")
        op("absorb","吸收 K 投影","qc wk","qa","利用乘法结合律把历史 K 的上投影移到当前查询，每头把 192 维内容 Query 转成 512 维。",cats=("dense",),formula=m.equation(_v("q′_h"),m.product(_v("q_c,h"),m.sup(_v("W_k,h"),m.mi("⊤")))))
        t("qa","q′",_shape("T",nh,dc),"映射入 latent 空间的查询；位置部分独立保留。")
        op("score","内容与位置点积","qa qr cs ks","s","分别执行 512 维内容点积与 64 维位置点积，再逐选中位置相加。",cats=("dense","elementwise"),formula=m.equation(m.indexed("S","t","h","k"),m.row(m.fn("dot",m.indexed("q′","t","h"),m.indexed("Cⱼ","t","k")),m.mo("+"),m.fn("dot",m.indexed("qr","t","h"),m.indexed("Rⱼ","t","k")))))
        score_shape = _shape("T",nh,"K")
        op("norm","按选中位置归一化","s j","p","按原始 QK 点积宽度 256 缩放；候选槽位若被因果或 padding 掩码屏蔽，权重为零。",cats=("reduction","elementwise"),formula=m.equation("P",m.fn(m.sub("softmax","K"),m.row(m.frac("S",16),m.mo("+"),_v("M_J")))))
        op("sum","聚合 latent","p cs","u","沿 K 个候选位置求加权和，仅聚合 512 维 latent。",cats=("dense",),formula=m.equation(m.indexed("U","t","h","r"),m.sum_over("k",0,m.row("K",m.mo("−"),1),m.product(m.indexed("P","t","h","k"),m.indexed("Cⱼ","t","k","r")))))
        t("u","U",_shape("T",nh,dc),"每个查询头在 latent 空间得到自己的聚合结果。")
        op("vup","聚合后展开 V","u wv","out","乘相应头的 V 权重。结合律给出与显式路径相同的加权 Value 和；有限精度实现可有舍入差异。",cats=("dense",),formula=_mat("O_h","U_h","W_v,h"))
    else:
        op("qjoin","拼接 Q","qc qr","q","沿每头特征轴拼接内容和位置查询。",cats=("layout",),formula=_call("Q","concat","q_c","q_r"))
        t("q","Q",_shape("T",nh,dn+dr),"完整的每头 Query。")
        op("kup","展开内容 K","c wk","kc","每个头用自己的 K 切片展开历史 latent。",cats=("dense",),formula=_mat("k_c,h","C","W_k,h"))
        t("kc","kc",_shape("L",nh,dn),"每个历史位置、每个头的内容 Key。")
        op("kjoin","拼接 K","kc kr","k","把同一份位置 Key 沿头轴广播，与每头的内容部分拼接。",cats=("layout",),formula=_call("K_h","concat","k_c,h","K_r"))
        t("k","K",_shape("L",nh,dn+dr),"每头完整 Key。")
        op("vup","展开 V","c wv","v","同一 C 分别乘各头的 V 权重。",cats=("dense",),formula=_mat("V_h","C","W_v,h"))
        t("v","V",_shape("L",nh,dv),"历史位置的分头 Value。")
        op("score","QK 点积","q k","s","同一头内，各查询与历史位置做 256 维点积。",cats=("dense",),formula=m.equation(_v("S_h"),m.product(_v("Q_h"),m.sup(_v("K_h"),m.mi("⊤")))))
        score_shape = _shape("T",nh,"L")
        op("norm","索引掩码与 Softmax","s j","p","每个查询的 J 外位置、未来位置和 padding 都被屏蔽；其余位置沿 L 归一化。",cats=("index","elementwise","reduction"),formula=m.equation("P",m.fn(m.sub("softmax","L"),m.row(m.frac("S",16),m.mo("+"),_v("M_J")))))
        op("sum","聚合 V","p v","out","用主注意力概率加权各头自己的 V。",cats=("dense",),formula=_mat("O_h","P_h","V_h"))
    t("s","S",score_shape,"主 MLA 的未归一化注意力分数。它和 DSA 的候选排名分数分别计算。")
    t("p","P",score_shape,"每头每个查询沿可见的选中位置归一化。",show=False)
    t("out","O",_shape("T",nh,dv),"两条路径输出同样形状的分头结果，交给公共输出投影。可打开另一条路径对照。","output",target="explicit" if absorbed else "absorbed")
    return g.finish()


def _rope(a):
    dr = a["qk_rope_head_dim"]
    g = _Diagram("rope","RoPE · 主 MLA","主 MLA 的 Q 位置分量逐头旋转，共享位置 Key 逐 token 旋转。下面展开一个 64 维向量。主分支使用 interleaved 输入约定。")
    t, op = g.tensor, g.op
    t("p","p","[T]","每个当前 token 在完整序列中的绝对位置。","input")
    t("w","ω",_shape(dr//2),"32 个固定频率。编号 j 从 0 到 31；官方 config 中的频率基数为 8,000,000。","constant")
    op("theta","位置角度","p w","theta_t","每个位置和频率相乘后得到一个角。",cats=("elementwise",),formula=m.equation(m.sub("ω","j"),m.sup(8000000,m.frac(m.product(m.row(m.mo("−"),2),"j"),dr)))+m.equation(m.indexed("θ","t","j"),m.product(m.sub("p","t"),m.sub("ω","j"))))
    t("theta_t","θ",_shape("T",dr//2),"每个位置的 32 个旋转角。")
    op("cs","正弦与余弦","theta_t","cos sin","对每个角取 sin 和 cos，可由所有头复用。",cats=("elementwise",),formula=_call("c","cos","θ")+_call("s","sin","θ"))
    t("cos","c",_shape("T",dr//2),"32 个余弦系数。",show=False)
    t("sin","s",_shape("T",dr//2),"32 个正弦系数。",show=False)
    t("z","z",_shape(dr),"主 MLA 中某个位置的单个待旋转向量。","input")
    op("rot","成对旋转","z cos sin","out","每对读取相邻的偶、奇分量 a=z[2j]、b=z[2j+1]；参考实现按所有 u 在前、所有 v 在后的顺序拼接。",cats=("elementwise","layout"),formula=m.equation("u",m.row(m.product("a","c"),m.mo("−"),m.product("b","s")))+m.equation("v",m.row(m.product("b","c"),m.mo("+"),m.product("a","s")))+_call("z′","concat","u","v"))
    t("out","z′",_shape(dr),"返回一个 64 维位置向量。其余内容特征绕过此算子。","output",show=False)
    return g.finish()


def _dsa(a):
    h, rq, ih, dw, dr = (a[k] for k in ("hidden_size","q_lora_rank","index_heads","index_head_dim","qk_rope_head_dim"))
    g = _Diagram("dsa","DSA · 完整索引器","Full 层为每个查询选择历史位置。32 个索引头合成一份排名，选出的 J 交给本层 64 个主注意力头，并可被后续 Shared 层复用。以下为参考实现的高精度数学路径。")
    t, op = g.tensor, g.op
    t("x","X",_shape("T",h),"本层输入 RMSNorm 的结果。","input")
    t("cq","cq",_shape("T",rq),"复用本层主 MLA 的归一化 Q latent。","input",target="mla")
    t("pos","cos, sin",_shape("T",dr//2)+" 各一份","与主 MLA 对应的相同绝对位置；具体内核须遵守其索引器旋转布局。","constant")
    t("wq","Wiq",_shape(rq,ih*dw),"独立的 Indexer Q 权重，按索引头组织列。","weight",stage="索引 Q/K")
    op("qproj","索引 Q 投影","cq wq","q0","投影并重排出 32 个头，每头 128 维。",cats=("dense","layout"),formula=_mat("q_0","c_q","W_iq"),stage="索引 Q/K")
    t("q0","qi₀",_shape("T",ih,dw),"每头前 64 维用于位置编码，后 64 维绕过。",stage="索引 Q/K")
    op("qrot","Q 部分旋转","q0 pos","q","旋转每头前 64 维，再与后 64 维拼接。",cats=("elementwise","layout"),formula=_call("Q_i","concat","q_rot","q_pass"),stage="索引 Q/K")
    t("q","Qi",_shape("T",ih,dw),"用于候选评分的索引 Query。",show=False,stage="索引 Q/K")
    t("wk","Wik",_shape(h,dw),"每个 token 只生成一个共享的索引 Key。","weight",stage="索引 Q/K")
    op("kproj","索引 K 投影","x wk","k0","直接使用 X 生成索引 Key。",cats=("dense",),formula=_mat("k_0","X","W_ik"),stage="索引 Q/K")
    t("k0","ki₀",_shape("T",dw),"未归一化的索引 Key。",stage="索引 Q/K")
    t("gb","γ, β",_shape(dw)+" 各一份","索引器 LayerNorm 的逐特征增益和偏置。","weight",stage="索引 Q/K")
    op("knorm","LayerNorm","k0 gb","kn","每行先减均值，再按方差归一化。Transformers v5.12.0 对该层指定 ε=10⁻⁶。",cats=("reduction","elementwise"),formula=m.equation("y",m.row(m.product("γ",m.frac(m.row("x",m.mo("−"),"μ"),m.sqrt(m.row(m.sup("σ",2),m.mo("+"),m.sup(10,m.row(m.mo("−"),6)))))),m.mo("+"),"β")),stage="索引 Q/K")
    t("kn","kiₙ",_shape("T",dw),"归一化的索引 Key。",show=False,stage="索引 Q/K")
    op("krot","K 部分旋转","kn pos","knw","旋转前 64 维并保留后 64 维，得到本次要写入的 Key。",cats=("elementwise","layout"),formula=_call("k_new","concat","k_rot","k_pass"),stage="索引 Q/K")
    t("knw","ki₊",_shape("T",dw),"本层新产生的索引 Key。",show=False,stage="索引 Q/K")
    t("prev","I₋",_shape("L−T",dw),"此 Full 层自己的既有索引缓存，独立于主 MLA 缓存。","cache",stage="索引 Q/K")
    op("append","追加索引 Key","prev knw","ik","沿位置轴将本次的 T 行写入索引缓存。",cats=("cachewrite","layout"),formula=_call("I","concat","I_prev","k_new"),stage="索引 Q/K")
    t("ik","I",_shape("L",dw),"候选历史索引 Key，每个位置一份，索引头间共享。","cache",stage="索引 Q/K")
    t("ww","Wih",_shape(h,ih),"将隐藏状态映射为每个索引头的评分系数。","weight",stage="索引打分")
    op("head","索引头权重","x ww","alpha","每个查询有一组头系数，参考实现按头数的平方根倒数缩放。",cats=("dense","elementwise"),formula=m.equation("α",m.frac(m.product("X",_v("W_ih")),m.sqrt(ih))),stage="索引打分")
    t("alpha","α",_shape("T",ih),"索引头的线性权重，不做 Softmax。",stage="索引打分")
    op("dot","缩放点积与 ReLU","q ik","r","每个索引头分别对共享历史 Key 做点积，乘 1/√128 后过 ReLU。",cats=("dense","elementwise"),formula=m.equation(m.indexed("R","t","h","l"),m.fn("ReLU",m.frac(m.fn("dot",m.indexed("Qi","t","h"),m.indexed("I","l")),m.sqrt(dw)))),stage="索引打分")
    t("r","R",_shape("T",ih,"L"),"每个索引头对每个候选历史位置的非负分数。",stage="索引打分")
    op("reduce","合并索引头","r alpha","f","在头轴做加权求和，每个查询得到一行位置排名分数。",cats=("dense","reduction"),formula=m.equation(m.indexed("F","t","l"),m.sum_over("h",0,ih-1,m.product(m.indexed("α","t","h"),m.indexed("R","t","h","l")))),stage="索引打分")
    t("f","F",_shape("T","L"),"仅用于索引选择，主注意力重新计算分数。",stage="索引打分")
    t("mask","M",_shape("T","L"),"未来与无效位置被屏蔽。长 prefill 中各查询的可见候选数可不同。","input",stage="索引打分")
    op("topk","掩码与 Top-K","f mask","j","按查询从可见候选中选至多 2048 个位置。固定宽度表示可能含屏蔽槽位；主注意力仍执行因果掩码。",cats=("elementwise","index"),formula=m.equation(_v("J_t"),m.fn("TopKIndices",m.row(_v("F_t"),m.mo("+"),_v("M_t")),"K")),stage="索引打分")
    t("j","J","[T, K]","K=min(2048,L)，有效位置数至多是 K 和该查询可见位置数的较小值。一个查询的所有主注意力头共享这份索引。","output",stage="索引打分")
    return g.finish()


def _sharing(a):
    g = _Diagram("indexshare","IndexShare · 跨层复用","层号从 0 起。0、1、2 层各生成自己的 J；之后 Full 层位于 6、10、…、74。其余 57 层沿用最近一个 Full 层的 J。图展开层 2–6 的边界。")
    t, op = g.tensor, g.op
    shape = _shape("T",a["hidden_size"])
    t("h2","H₂",shape,"第 2 层的输入。","input")
    # A full block has two outputs: its updated hidden state and the indices.
    op("b2","层 2 · Full","h2","h3 j2","这一层的输入经归一化后计算新的 J₂；本层自己的 MLA 使用 J₂，FFN 使用稠密 SwiGLU。",target="dsa")
    t("j2","J₂","[T, K]","在第 2 层生成。第 2、3、4、5 层各自的 MLA 使用同一组 token 位置，但分别打分。",target="dsa")
    for layer in (3,4,5):
        t(f"h{layer}",f"H{layer}",shape,"来自前一层的隐藏状态，必须按层依次推进。",show=False)
        op(f"b{layer}",f"层 {layer} · Shared",f"h{layer} j2",f"h{layer+1}",
           "该层用自己的隐藏状态、权重和主 KV 缓存执行 MLA，再执行 MoE。跨层传递的是位置索引。",target="layer-moe")
    t("h6","H₆",shape,"第 5 层输出。",show=False)
    op("b6","层 6 · Full","h6","h7 j6","重新计算 J₆，第 6–9 层使用这一组索引。第 6 层使用 MoE；点入本层的 Full MLA。",target="mla")
    t("h7","H₇",shape,"进入下一层（第 7 层）。","output",show=False)
    t("j6","J₆","[T, K]","后续 Shared 层继续使用第 6 层选出的历史位置。","output")
    return g.finish()


def _moe(a):
    h, e, k, width = (a[key] for key in ("hidden_size","experts_per_layer","experts_per_token","moe_intermediate_size"))
    g = _Diagram("moe","MoE · 路由与合并","每个 token 在 256 个路由专家中选择 8 个，并经过 1 个共享专家。选择哪些专家和为这些专家的输出分配多少权重，分别读取两种评分。")
    t, op = g.tensor, g.op
    t("x","X",_shape("T",h),"本层第二次 RMSNorm 的输出。","input")
    t("wr","Wr",_shape(h,e),"门控投影的权重。参考实现的路由打分使用 FP32。","weight",stage="路由")
    op("score","路由投影与 sigmoid","x wr","s","每行生成 256 个 [0,1] 内的专家得分。",cats=("dense","elementwise"),formula=m.equation("S",m.fn("sigmoid",m.product("X",_v("W_r")))),stage="路由")
    t("s","S",_shape("T",e),"原始 sigmoid 得分，从这里取出最终权重的分子。",stage="路由")
    t("bias","b",_shape(e),"checkpoint 的专家选择校正 buffer。它只影响入选名单，部署时与模型常量一起读取。","constant",stage="路由")
    op("choose","校正后选专家","s bias","ids","每个 token 按 S+b 排名选择 8 个专家 ID。本配置的 n_group=topk_group=1，组选择不会再剔除其他组。",cats=("elementwise","index"),formula=m.equation("I",m.fn("TopKIndices",m.row("S",m.mo("+"),"b"),k)),stage="路由")
    t("ids","I",_shape("T",k),"每行的 8 个专家编号。",stage="路由")
    op("scale","归一化与缩放","s ids","weights","按 I 从未加校正项的 S 取回得分。每行归一化后乘配置中的 2.5；实现分母加 10⁻²⁰。",cats=("index","elementwise","reduction"),formula=m.equation(m.indexed("w","t","j"),m.product(m.mn("2.5"),m.frac(m.indexed("S","t",m.indexed("I","t","j")),m.row(m.sum_over("i",0,k-1,m.indexed("S","t",m.indexed("I","t","i"))),m.mo("+"),m.sup(10,m.row(m.mo("−"),20)))))),stage="路由")
    t("weights","w",_shape("T",k),"只用于路由专家输出，每个 token 对应 8 个系数。",stage="路由",show=False)
    op("dispatch","按专家分发","x ids","xe map","按 ID 将 token 行分组。Mₑ 是分到专家 e 的行数，所有 Mₑ 之和为 8T。",cats=("index","layout"),formula=_call("X_e","GatherRows","X","I"),stage="专家执行")
    t("xe","Xₑ",_shape("Mₑ",h),"专家 e 收到的输入。逻辑上有多组，大小随路由结果而变。",stage="专家执行")
    t("map","行映射","[8T, 2]","每个分发项记录原 token 位置和它在 Top-8 中的槽位，供回写对齐。物理内核可用等价的紧凑编码。",stage="专家执行")
    op("route","路由专家 SwiGLU","xe","ye",f"每个被激活的专家拥有独立三组权重，中间宽度为 {width}。",stage="专家执行",target="ffn-expert")
    t("ye","Yₑ",_shape("Mₑ",h),"每个专家的局部输出，行仍按分发顺序排列。",show=False,stage="专家执行")
    op("combine","加权回写","ye map weights","yr","将专家结果逐项乘对应的路由系数，按原 token 累加，消去专家槽位轴。",cats=("index","elementwise","reduction"),formula=m.equation(_v("Y_r"),m.sum_over("j",0,k-1,m.product(m.indexed("w","t","j"),m.fn(m.sub("E",m.indexed("I","t","j")),m.sub("X","t"))))),stage="专家执行")
    t("yr","Yr",_shape("T",h),"每个 token 聚合后的路由专家输出。",stage="专家执行")
    op("shared","共享专家 SwiGLU","x","ys","一个独立的共享专家处理所有 T 行，不乘路由专家的得分。",target="ffn-expert")
    t("ys","Ys",_shape("T",h),"共享专家对每个 token 的结果。",show=False)
    op("add","合并专家输出","yr ys","y","逐元素相加；第二次残差加由上一级 Decoder 完成。",cats=("elementwise",),formula=_add("Y","Y_r","Y_s"))
    t("y","Y",_shape("T",h),"交给本层第二次残差加。","output",show=False)
    return g.finish()


def build(arch: dict) -> dict:
    """Build the GLM-5.2 learning view from BPC architecture metadata.

    The dense FFN width, routing scale and per-layer ordering are additionally
    established by the checkpoint's config.json, whose fields are linked above.
    """
    # BPC groups by cost, whereas the viewer depicts the physical layer order.
    # The official checkpoint's intermediate_size is absent from BPC metadata.
    dense_width = arch.get("intermediate_size", 12288)
    modules = [
        _overview(arch), _layer(arch, False), _layer(arch, True),
        _mla(arch), _mla(arch, shared=True), _attn(arch, True), _attn(arch, False),
        _sharing(arch), _dsa(arch), _rope(arch),
        swiglu("ffn-dense","稠密 SwiGLU",arch["hidden_size"],dense_width),
        _moe(arch),
        swiglu("ffn-expert","专家 SwiGLU",arch["hidden_size"],arch["moe_intermediate_size"]),
    ]
    attention_views = [
        {"id": "absorbed", "title": "权重吸收"},
        {"id": "explicit", "title": "显式展开"},
    ]
    for diagram in modules:
        if diagram["id"] in {"mla", "mla-shared", "absorbed", "explicit"}:
            diagram["views"] = attention_views
    return {"modules": modules, "sources": SOURCES}

"""Reusable SwiGLU dataflow for dense FFNs and individual MoE experts."""

from .graph import module, node
from .mathml import equation, frac, indexed, mi, mo, product, row, sub, sum_over, sup


def swiglu(module_id, title, hidden, intermediate):
    """Return X → (SiLU(X Wg) ⊙ X Wu) Wd, with logical right-multiply weights."""
    input_shape = f"[T, {hidden}]"
    inner_shape = f"[T, {intermediate}]"
    up_weight = f"[{hidden}, {intermediate}]"
    down_weight = f"[{intermediate}, {hidden}]"
    input_stage = "输入投影"
    gate_stage = "SwiGLU 门控"
    output_stage = "输出投影"

    def project(result, source, weight_tag, reduction):
        weight = sub("W", weight_tag)
        body = product(indexed(source, "t", "i"), indexed(weight, "i", "j"))
        return (
            equation(result, product(source, weight))
            + equation(indexed(result, "t", "j"), sum_over("i", 0, reduction - 1, body))
        )

    gij = indexed("G", "t", "j")
    aij = indexed("A", "t", "j")
    uij = indexed("U", "t", "j")
    silu = equation(aij, frac(gij, row(1, mo("+"), sup(mi("e"), row(mo("−"), gij)))))
    multiply = equation(indexed("Z", "t", "j"), product(aij, uij))

    nodes = [
        node("X", "X", "input", "T 为送入本 FFN 的 token 行数。两条投影分支读取同一个输入。",
             shape=input_shape, title="FFN 输入", stage=input_stage),
        node("Wg", "Wg", "weight", "门控投影权重。图中的逻辑布局按 X 右乘 W 书写。",
             shape=up_weight, title="门控权重", stage=input_stage),
        node("Wu", "Wu", "weight", "上投影权重。输出列与门控投影的中间特征一一对应。",
             shape=up_weight, title="上投影权重", stage=input_stage),
        node("gate", "Gate 投影", "op", "每个 token 与门控权重相乘，计算每个中间特征的门控输入。",
             title="门控投影", formula=project("G", "X", "g", hidden),
             categories=("dense",), stage=input_stage),
        node("up", "Up 投影", "op", "同一个 token 使用独立的上投影权重，生成与 G 形状相同的特征。",
             title="特征上投影", formula=project("U", "X", "u", hidden),
             categories=("dense",), stage=input_stage),
        node("G", "G", "tensor", "送入 SiLU 的门控投影结果。", shape=inner_shape,
             title="门控分支张量", stage=input_stage),
        node("U", "U", "tensor", "这条支路直接参与逐元素乘法。", shape=inner_shape,
             title="上投影张量", stage=input_stage),
        node("silu", "SiLU", "op", "每个门控值 g 独立计算 g · sigmoid(g)。",
             title="门控激活", formula=silu, categories=("elementwise",), stage=gate_stage),
        node("A", "A", "tensor", "门控分支的激活结果，与 G 具有相同的轴与形状。",
             shape=inner_shape, title="SiLU 输出", stage=gate_stage, show_shape=False),
        node("mul", "逐元素乘", "op", "A 与 U 使用相同的 token 和特征索引。按相同列区间切分两支时，这一步可在各设备上完成。",
             title="门控乘法", formula=multiply, categories=("elementwise",), stage=gate_stage),
        node("Z", "Z", "tensor", "门控后的特征，送入下投影。", shape=inner_shape,
             title="门控输出", stage=gate_stage, show_shape=False),
        node("Wd", "Wd", "weight", "下投影权重。如果输入 Z 沿中间特征轴切分，可按相同区间分配 Wd 的行。",
             shape=down_weight, title="下投影权重", stage=output_stage),
        node("down", "Down 投影", "op", "沿中间特征轴做乘加归约，输出隐藏维度。若该归约轴分布在多颗 NPU，需要合并各分片的部分和。",
             title="特征下投影", formula=project("Y", "Z", "d", intermediate),
             categories=("dense",), stage=output_stage),
        node("Y", "Y", "output", "本 FFN 当前 token 行的输出，恢复输入的隐藏维度。",
             shape=input_shape, title="FFN 输出", stage=output_stage),
    ]
    edges = [
        ("X", "gate"), ("Wg", "gate"), ("gate", "G"), ("G", "silu"), ("silu", "A"),
        ("X", "up"), ("Wu", "up"), ("up", "U"), ("A", "mul"), ("U", "mul"),
        ("mul", "Z"), ("Z", "down"), ("Wd", "down"), ("down", "Y"),
    ]
    return module(module_id, title,
                  f"每个 token 从 {hidden} 维投影到两组 {intermediate} 维特征，经过 SwiGLU 门控后投回 {hidden} 维。",
                  nodes, edges)

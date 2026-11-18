"""Shared, fixed word tiers and training contexts."""

WORD_SETS = {
    "intensifier": [
        ["okay", "fine"],
        ["decent", "solid"],
        ["good", "nice"],
        ["great", "wonderful", "terrific", "awesome"],
        ["excellent", "superb", "outstanding", "brilliant", "amazing", "incredible", "fantastic"],
        ["perfect", "flawless"],
    ],
    "intensifier_7tier": [
        ["okay", "fine"],
        ["decent", "solid"],
        ["good", "nice"],
        ["great", "wonderful", "terrific", "awesome"],
        ["excellent", "superb", "outstanding", "brilliant"],
        ["amazing", "incredible", "fantastic"],
        ["perfect", "flawless"],
    ],
    # valence spans two poles. if the model codes valence and extremeness
    # separately, this path folds into a V and inflates tortuosity. if you run
    # it, call the result a sentiment scale, not an intensifier scale.
    "valence": [[w] for w in ["terrible", "awful", "bad", "poor", "mediocre", "okay",
                              "decent", "good", "great", "excellent", "amazing",
                              "fantastic", "perfect"]],
}

if RANDOM_BASELINE:
    torch.manual_seed(SEED)
    model.init_weights()
    # TransformerLens init_weights only redraws parameters named W_*. biases
    # (b_Q, b_K, b_V, b_O, b_in, b_out, b_U) and LayerNorm scale/shift keep
    # their PRETRAINED values, so the "untrained" model isn't. reset them.
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "W_" not in n:
                p.fill_(1.0) if n.endswith(".w") else p.zero_()
    n_bias = sum(1 for n, _ in model.named_parameters() if "W_" not in n)
    print(f"RANDOM BASELINE: weights re-initialized, {n_bias} bias/LN params reset")

N

# Frozen before the first held-out run. Directions and spans use FRAMES only.
EVAL_FRAMES = [
    "The craftsmanship of this chair is",
    "After a week of use, I would say the camera is",
    "As far as public transport goes, this route is",
    "Judging by the final result, the renovation was",
    "For a beginner, your technique is",
    "Compared with our expectations, the delivery was",
    "What we received from the supplier was",
    "Despite the limited budget, the animation was",
    "Having tested both options, I think this design is",
    "According to the reviewers, the translation is",
    "When it comes to accuracy, this instrument is",
    "Given how little time they had, their work was",
    "The quality of the stitching is",
    "From a visitor's perspective, the exhibition is",
    "If you ask the residents, the neighborhood is",
    "Without considering the price, the furniture is",
    "The way the team handled the emergency was",
    "For everyday tasks, the battery life is",
    "Taking everything into account, the workshop was",
    "Although the packaging was plain, the product itself was",
]
assert len(EVAL_FRAMES) == 20 and not set(FRAMES) & set(EVAL_FRAMES)

"""Agent tools, exposed over MCP: generate_images, pseudo_label, judge_images,
train_detector, evaluate, analyze_failures. Each tool loads its model, works through a batch
and releases the model again, so only one large model sits in unified memory at a time."""

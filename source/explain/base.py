class LocalExplainer(object):
    def __init__(self, model, device, **kwargs):
        self.model = model.eval().to(device)
        self.device = device
        self.explainer_hypers = kwargs

    def compute_explanation(self, target_graph, target_class, num_classes):
        raise NotImplementedError

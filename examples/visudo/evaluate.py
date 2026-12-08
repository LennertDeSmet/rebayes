from rebayes.core.quantities import AtomicQuantity, Quantity


def get_accuracy_metric(accuracy: Quantity) -> Quantity:
    def compute_accuracy(batch, space, **kwargs):
        pred = accuracy(batch, space="log", **kwargs)
        pred = pred["solved"]

        labels = batch[1].to(pred.device)
        return (pred == labels).float()

    return AtomicQuantity(compute_accuracy)

"""The inference-only PEFT cache owned by one serialized Gemma worker."""

from collections import OrderedDict
from contextlib import contextmanager

from adapter_routes import identity
from gemma_trial import check_adapter
from incremental import DEFAULT, valid_name
from runtime import require


def resolve(root, ref):
    name = ref["name"]
    if name == DEFAULT:
        path = root / "recovery" / "adapter-2"
    else:
        require(valid_name(name), "Invalid adapter ID")
        path = root / "versions" / name
    require(path.resolve() == path, "Adapter directory is not local")
    actual = identity(check_adapter(path))
    require(actual == ref["identity"], "Approved adapter changed")
    return path


class ResidentAdapters:
    """Never merge into the 4-bit base. Keep at most four LoRAs and one blend."""

    def __init__(self, model, root, initial):
        self.model = model
        self.root = root
        self.saved = "default"
        self.entries = OrderedDict([(tuple(initial), self.saved)])
        self.sequence = 0
        self.blend = None
        self.select(self.saved)

    def select(self, slot):
        self.model.set_adapter(slot, inference_mode=True)
        self.model.eval()
        require(self.model.active_adapter == slot, "Adapter selection failed")

    def new_slot(self):
        self.sequence += 1
        return f"route_{self.sequence}"

    def remove(self, slot):
        if slot in self.model.peft_config:
            self.model.delete_adapter(slot)

    def load(self, ref, protected):
        key = tuple(ref["identity"])
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]
        path = resolve(self.root, ref)
        if len(self.entries) >= 4:
            oldest = next(
                k
                for k, v in self.entries.items()
                if v != self.saved and k not in protected
            )
            self.remove(self.entries[oldest])
            del self.entries[oldest]
        slot = self.new_slot()
        try:
            result = self.model.load_adapter(
                path, adapter_name=slot, is_trainable=False, local_files_only=True
            )
            require(
                not result.missing_keys and not result.unexpected_keys,
                "Adapter has incompatible parameters",
            )
            resolve(self.root, ref)
        except Exception:
            self.remove(slot)
            raise
        self.entries[key] = slot
        return slot

    def target(self, refs, first_percent=None):
        require(isinstance(refs, list) and len(refs) in (1, 2), "Invalid route")
        keys = [tuple(ref["identity"]) for ref in refs]
        if len(keys) == 1:
            require(first_percent is None, "Unexpected blend weight")
            return self.load(refs[0], keys)
        require(
            type(first_percent) is int
            and 0 < first_percent < 100
            and keys[0] != keys[1],
            "Invalid adapter blend",
        )
        signature = (*keys, first_percent)
        if self.blend and self.blend[0] == signature:
            return self.blend[1]
        if self.blend:
            self.remove(self.blend[1])
            self.blend = None
        slots = [self.load(ref, keys) for ref in refs]
        slot = self.new_slot()
        try:
            self.model.base_model.add_weighted_adapter(
                slots,
                [first_percent / 100, (100 - first_percent) / 100],
                slot,
                combination_type="cat",
            )
        except Exception:
            self.remove(slot)
            raise
        self.blend = (signature, slot)
        return slot

    def restore(self):
        try:
            self.select(self.saved)
        except Exception as exc:
            # Exit the worker before accepting another prompt in an unknown state.
            raise SystemExit("Could not restore saved adapter") from exc

    @contextmanager
    def use(self, refs, first_percent=None):
        if not refs:
            yield
            return
        try:
            self.select(self.target(refs, first_percent))
            yield
        finally:
            self.restore()

    def activate(self, ref):
        try:
            slot = self.target([ref])
            self.select(slot)
            self.saved = slot
        except Exception:
            self.restore()
            raise

    @property
    def count(self):
        return len(self.entries) + int(self.blend is not None)

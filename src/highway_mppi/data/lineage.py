"""Source identities consumed by fitting and checkpoint selection."""

KEYS = ("group_splits", "root_splits", "recording_splits", "sample_splits")


def split_identities(rows):
    result = {key: {} for key in KEYS}
    result["identities_complete"] = True
    for row in rows:
        if row.get("identity_provenance") == "file_local_only":
            result["identities_complete"] = False
        split = row["split"]
        root = row.get("root_id", row.get("metadata", {}).get("layout", {}).get("group_id", row["scene_id"]))
        identities = {"group_splits": row["group_id"], "root_splits": root,
                      "sample_splits": row["sample_id"]}
        if row["source"] in ("highd", "exid"):
            identities["recording_splits"] = f"{row['source']}:recording:{int(row['recording_id'])}"
        for key, identity in identities.items():
            if result[key].setdefault(identity, split) != split:
                raise ValueError(f"{key} identity leaks across splits: {identity}")
    return result


def _identity(key, value):
    if key == "recording_splits":
        source, kind, number = value.split(":")
        if source not in ("highd", "exid") or kind != "recording" or not number.isdigit():
            raise ValueError(f"invalid source recording identity: {value}")
        return f"{source}:recording:{int(number)}"
    return value


def _used(metadata):
    result = {key: {} for key in KEYS}
    for key in KEYS:
        for value, split in metadata.get(key, {}).items():
            identity = _identity(key, value)
            if split in ("train", "dev") and result[key].get(identity) != "train":
                result[key][identity] = split
    return result


def check_holdouts(used, current):
    for key in KEYS:
        for identity, split in current.get(key, {}).items():
            previous = used[key].get(_identity(key, identity))
            if ((split == "test" and previous in ("train", "dev"))
                    or (split == "dev" and previous == "train")):
                raise ValueError(f"checkpoint split leaks into current {split}: {identity}")


def training_lineage(current, parent):
    current = current or {}
    complete = (all(key in current for key in KEYS) and bool(current.get("group_splits"))
                and current.get("identities_complete", True) is True)
    used = _used(current)
    if parent is not None:
        ancestor = parent.get("training_lineage", {})
        # A legacy checkpoint may identify its immediate dataset but still
        # lack information about earlier checkpoints. Preserve all known uses.
        previous = _used(ancestor or parent.get("training_data", {}))
        complete = complete and ancestor.get("complete") is True
        check_holdouts(previous, current)
        for key in KEYS:
            for identity, split in previous[key].items():
                if used[key].get(identity) != "train":
                    used[key][identity] = split
    return {"version": 1, "complete": complete, **used}


def require_independent_test(metadata, rows):
    lineage = metadata.get("training_lineage", {})
    if lineage.get("complete") is not True or any(key not in lineage for key in KEYS):
        raise ValueError("independent evaluation requires complete training lineage; "
                         "retrain from identified groups/recordings. This checkpoint supports inference.")
    identities = split_identities(rows)
    if not identities["identities_complete"]:
        raise ValueError("independent evaluation requires stable group/root identities for test observations")
    check_holdouts(lineage, identities)

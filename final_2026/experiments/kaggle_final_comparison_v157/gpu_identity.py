"""Compare UUID values, not their display formatting; bind CUDA0 to its NVML row."""
import csv,uuid

def normalize_uuid(value):
    if isinstance(value,uuid.UUID):return value.hex
    if isinstance(value,(bytes,bytearray,memoryview)):
        raw=bytes(value)
        if len(raw)==16:return uuid.UUID(bytes=raw).hex
        value=raw.decode('ascii')
    if value is None:raise AssertionError('PyTorch did not expose a GPU UUID; cannot verify the physical GPU.')
    text=str(value).strip()
    if text.lower().startswith('gpu-'):text=text[4:]
    try:return uuid.UUID(text).hex
    except (ValueError,AttributeError) as exc:
        raise AssertionError(f'Unrecognized GPU UUID representation: {value!r}. Send this diagnostic; do not skip GPU verification.') from exc

def match_gpu_identity(torch_uuid,inventory):
    key=normalize_uuid(torch_uuid)
    rows=[r for r in csv.reader(inventory.splitlines()) if len(r)==3]
    matches=[r for r in rows if normalize_uuid(r[1].strip())==key]
    assert len(matches)==1,(
        f'Visible CUDA GPU UUID {torch_uuid!r} has no unique nvidia-smi match. '
        f'Inventory: {inventory!r}. Restart the session and rerun Step1; do not remove this check.')
    row=matches[0]
    assert 'T4' in row[2],f'T4 required; matched GPU is {row[2].strip()}'
    return dict(physical_GPU_index=int(row[0].strip()),physical_GPU_UUID='GPU-'+str(uuid.UUID(hex=key)),
                normalized_GPU_UUID=key,PyTorch_UUID_repr=repr(torch_uuid),nvidia_smi_UUID=row[1].strip(),
                UUID_match_verified=True,UUID_check='normalized UUID value; actual visible CUDA0 mapped to inventory')

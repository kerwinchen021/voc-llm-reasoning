"""Import one verified, stopped training allocation without changing prior results."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

from scripts.audit_compare_study import digest, require
from scripts.stop_gain_lora import ART


def import_archive(private):
    private = Path(private); archive = private/'results.tar.gz'; output = ART/'run'
    require(not output.exists(), 'Never overwrite an imported training run')
    completed = json.loads((private/'completed.json').read_text())
    account = json.loads((private/'search_accounting.json').read_text())
    source = json.loads((ART/'SOURCE_BUNDLE.json').read_text())
    allocated = json.loads((ART/'ALLOCATED_PROFILE.json').read_text())
    require(completed['provider_gpu_stopped'] and completed['archive_sha256'] == digest(archive)
        and completed['source_commit'] == source['source_commit'] == allocated['source_commit'], 'Archive/source not verified')
    attempts = [path for path in private.glob('attempt-*') if (path/'instance_before.json').exists()]
    require(len(attempts) == 1, 'Reconcile the complete single allocation')
    attempt = attempts[0]
    before = json.loads((attempt/'instance_before.json').read_text())
    after = json.loads((attempt/'instance_after.json').read_text())
    require(after['status'] == 'TERMINATED' and before['name'] == after['name'] == allocated['vm']
        and account['instance_before_sha256'] == digest(attempt/'instance_before.json')
        and account['instance_after_sha256'] == digest(attempt/'instance_after.json'), 'GPU stop evidence changed')
    start = before.get('lastStartTimestamp', before['creationTimestamp']); stop = after['lastStopTimestamp']
    seconds = math.ceil((datetime.fromisoformat(stop)-datetime.fromisoformat(start)).total_seconds())
    total = account['prior_planning_usd']+account['storage_network_reserve_usd']+account['failed_request_reserve_usd']+seconds*account['hourly_guard_usd']/3600
    require(seconds == account['allocated_seconds'] and abs(total-account['current_planning_usd']) < 1e-9
        and abs(total-completed['closed_planning_usd']) < 1e-9 and total <= 70.
        and seconds <= allocated['provider_seconds_limit']+allocated['shutdown_cushion_seconds'], 'Carried allocation account differs')
    files = []; unpacked = 0
    with tarfile.open(archive, 'r:gz') as handle:
        members = handle.getmembers(); require(len(members) <= 100, 'Unexpected archive member count')
        names = set()
        for member in members:
            path = PurePosixPath(member.name)
            require(not path.is_absolute() and '..' not in path.parts and path.parts[:2] == ('outputs', 'stop-gain-lora')
                and (member.isdir() or member.isfile()) and member.name not in names, 'Unsafe archive member')
            names.add(member.name); unpacked += member.size
            require(unpacked <= 128*1024**2 and member.size <= 64*1024**2, 'Unexpected pretrained/oversized artifact')
            if member.isdir(): continue
            relative = Path(*path.parts[2:]); require(relative.parts, 'Invalid output file')
            files.append((relative, handle.extractfile(member).read()))
    output.mkdir()
    for relative, raw in files:
        destination = output/relative; destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle: handle.write(raw)
    require((output/'exit_code.txt').read_text().strip() == '0'
        and json.loads((output/'model/TRAINING_REPORT.json').read_text())['status'] == 'complete', 'Preserved archive contains incomplete training')
    price = allocated['price']
    closed = dict(status='closed_gpu_stopped_archive_verified', verified_at_utc=datetime.now(timezone.utc).isoformat(),
        vm=allocated['vm'], zone=allocated['zone'], source_commit=source['source_commit'], archive_sha256=digest(archive),
        provider_start_utc=start, provider_stop_utc=stop, rounded_allocated_seconds=seconds,
        prior_closed_planning_usd=account['prior_planning_usd'], storage_network_reserve_usd=account['storage_network_reserve_usd'],
        failed_request_reserve_usd=account['failed_request_reserve_usd'], hourly_guard_usd=account['hourly_guard_usd'],
        closed_incremental_conservative_planning_usd=total-account['prior_planning_usd'],
        closed_cumulative_conservative_planning_usd=total, remaining_to_authorized_cap_usd=70.-total,
        allocated_gpu_only_catalog_usd=seconds*price['gpu_usd_per_hour']/3600,
        allocated_gpu_cpu_memory_catalog_usd=seconds*price['gpu_cpu_memory_usd_per_hour']/3600,
        invoice_claim=False, coupon_balance_claim=False, new_answer_rollouts=0, independent_serving_test=False,
        temporary_vm_disk_image_cleanup_pending=True,
        private_evidence_sha256={str(path.relative_to(private)): digest(path) for path in
            (attempt/'instance_before.json', attempt/'instance_after.json', private/'search_accounting.json',
                private/'completed.json', private/'source_image.json', private/'source_disk_before.json')})
    (ART/'FINAL_ALLOCATION.json').write_text(json.dumps(closed, indent=2)+'\n')
    imported = dict(status='imported', source_sha256=digest(__file__), archive_sha256=digest(archive),
        files=len(files), unpacked_bytes=unpacked, source_commit=source['source_commit'],
        frozen_A64_B64_modified=False, file_sha256={str(relative): digest(output/relative) for relative, _ in files})
    (ART/'IMPORT.json').write_text(json.dumps(imported, indent=2)+'\n')
    return closed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--private', required=True); args = parser.parse_args()
    result = import_archive(args.private)
    print(json.dumps({key: result[key] for key in ('status', 'rounded_allocated_seconds', 'closed_cumulative_conservative_planning_usd')}))

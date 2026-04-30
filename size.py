import os

def get_size(path):
    """Return total size of a file or directory"""
    total_size = 0

    if os.path.isfile(path):
        return os.path.getsize(path)

    for dirpath, dirnames, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.exists(fp):
                total_size += os.path.getsize(fp)

    return total_size


def human_readable(size):
    """Convert size to human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024


# Automatically take script location as root directory
root_dir = os.path.dirname(os.path.abspath(__file__))

print(f"\nSizes inside: {root_dir}\n")

grand_total = 0  # <-- added

for item in os.listdir(root_dir):
    full_path = os.path.join(root_dir, item)

    # Skip the script itself (optional)
    if full_path == os.path.abspath(__file__):
        continue

    size = get_size(full_path)
    grand_total += size  # <-- accumulate

    print(f"{item:<40} {human_readable(size)}")

# print total
print("\n" + "-" * 55)
print(f"{'TOTAL':<40} {human_readable(grand_total)}")

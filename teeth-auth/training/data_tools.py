#!/usr/bin/env python3
"""
Dataset validation and splitting utilities for teeth authentication.
"""

import argparse
import shutil
import random
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set


from typing import Optional

def extract_subject_id(filename: str) -> Optional[str]:
    """
    Extract subject ID from filename pattern: a_<ID>_*.jpg
    Example: a_001_02.jpg -> 001
    """
    parts = filename.split('_')
    if len(parts) >= 2 and parts[0] == 'a':
        return parts[1]
    return None


def get_subjects_from_split(split_path: Path) -> Set[str]:
    """Get all unique subject IDs from a split directory."""
    subjects = set()
    
    if not split_path.exists():
        return subjects
    
    # Walk through all subdirectories (CaS, CoS, etc.)
    for subdir in split_path.iterdir():
        if not subdir.is_dir():
            continue
        
        for img_file in subdir.glob('*.jpg'):
            subject_id = extract_subject_id(img_file.name)
            if subject_id:
                subjects.add(subject_id)
    
    return subjects


def check_dataset(root: Path) -> bool:
    """
    Validate dataset structure and check for subject overlap across splits.
    Returns True if validation passes.
    """
    print(f"Checking dataset at: {root}")
    print("=" * 80)
    
    splits = ['Training', 'Validation', 'Testing']
    split_subjects = {}
    all_valid = True
    
    # Check each split
    for split in splits:
        split_path = root / split
        if not split_path.exists():
            print(f"❌ ERROR: Split '{split}' not found at {split_path}")
            all_valid = False
            continue
        
        subjects = get_subjects_from_split(split_path)
        split_subjects[split] = subjects
        
        # Count images per subject
        subject_counts = defaultdict(int)
        for subdir in split_path.iterdir():
            if not subdir.is_dir():
                continue
            for img_file in subdir.glob('*.jpg'):
                subject_id = extract_subject_id(img_file.name)
                if subject_id:
                    subject_counts[subject_id] += 1
        
        print(f"\n{split}:")
        print(f"  Subjects: {len(subjects)}")
        print(f"  Total images: {sum(subject_counts.values())}")
        if subjects:
            avg_imgs = sum(subject_counts.values()) / len(subjects)
            min_imgs = min(subject_counts.values())
            max_imgs = max(subject_counts.values())
            print(f"  Images per subject: avg={avg_imgs:.1f}, min={min_imgs}, max={max_imgs}")
    
    print("\n" + "=" * 80)
    
    # Check for overlap
    if len(split_subjects) >= 2:
        print("\nChecking for subject overlap across splits:")
        print("-" * 80)
        
        overlap_found = False
        splits_list = list(split_subjects.keys())
        
        for i, split1 in enumerate(splits_list):
            for split2 in splits_list[i+1:]:
                overlap = split_subjects[split1] & split_subjects[split2]
                if overlap:
                    print(f"❌ WARNING: {len(overlap)} subjects overlap between {split1} and {split2}")
                    print(f"   Overlapping IDs: {sorted(list(overlap))[:10]}{'...' if len(overlap) > 10 else ''}")
                    overlap_found = True
                    all_valid = False
                else:
                    print(f"✓ No overlap between {split1} and {split2}")
        
        if not overlap_found:
            print("\n✓ Dataset is person-disjoint across all splits!")
    
    print("=" * 80)
    
    if all_valid:
        print("\n✓ Dataset validation PASSED")
    else:
        print("\n❌ Dataset validation FAILED - please fix the issues above")
    
    return all_valid


def build_splits(source_dir: Path, output_dir: Path, 
                 train_ratio: float = 0.7, 
                 val_ratio: float = 0.15,
                 test_ratio: float = 0.15,
                 seed: int = 42) -> None:
    """
    Build person-disjoint train/val/test splits from a flat directory.
    
    Args:
        source_dir: Directory containing all images
        output_dir: Output directory for splits
        train_ratio: Proportion of subjects for training
        val_ratio: Proportion of subjects for validation
        test_ratio: Proportion of subjects for testing
        seed: Random seed for reproducibility
    """
    print(f"Building splits from: {source_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Split ratios - Train: {train_ratio}, Val: {val_ratio}, Test: {test_ratio}")
    print("=" * 80)
    
    # Collect all images by subject
    subject_images: Dict[str, List[Path]] = defaultdict(list)
    
    for img_file in source_dir.glob('**/*.jpg'):
        subject_id = extract_subject_id(img_file.name)
        if subject_id:
            subject_images[subject_id].append(img_file)
    
    if not subject_images:
        print("❌ ERROR: No images found with pattern a_<ID>_*.jpg")
        return
    
    print(f"Found {len(subject_images)} subjects with {sum(len(imgs) for imgs in subject_images.values())} images")
    
    # Split subjects
    random.seed(seed)
    subjects = sorted(subject_images.keys())
    random.shuffle(subjects)
    
    n_subjects = len(subjects)
    n_train = int(n_subjects * train_ratio)
    n_val = int(n_subjects * val_ratio)
    
    train_subjects = subjects[:n_train]
    val_subjects = subjects[n_train:n_train + n_val]
    test_subjects = subjects[n_train + n_val:]
    
    print("\nSplit subjects:")
    print(f"  Training: {len(train_subjects)} subjects")
    print(f"  Validation: {len(val_subjects)} subjects")
    print(f"  Testing: {len(test_subjects)} subjects")
    
    # Create output directories
    splits = {
        'Training': train_subjects,
        'Validation': val_subjects,
        'Testing': test_subjects
    }
    
    for split_name, split_subjects in splits.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectory (using 'all' as category)
        category_dir = split_dir / 'all'
        category_dir.mkdir(exist_ok=True)
        
        # Copy images
        n_copied = 0
        for subject_id in split_subjects:
            for img_path in subject_images[subject_id]:
                dest_path = category_dir / img_path.name
                shutil.copy2(img_path, dest_path)
                n_copied += 1
        
        print(f"  {split_name}: Copied {n_copied} images")
    
    print("\n✓ Splits created successfully!")
    print("\nVerifying splits...")
    check_dataset(output_dir)


def main():
    parser = argparse.ArgumentParser(
        description='Dataset validation and splitting tools for teeth authentication',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Check existing dataset for overlap
  python data_tools.py --root ../Teeth_Dataset --check
  
  # Build splits from flat directory
  python data_tools.py --build_splits --source /path/to/flat/images --output ./Teeth_Dataset
        """
    )
    
    parser.add_argument('--root', type=str, 
                        help='Root directory of dataset (with Training/Validation/Testing subdirs)')
    parser.add_argument('--check', action='store_true',
                        help='Check dataset for person overlap across splits')
    
    parser.add_argument('--build_splits', action='store_true',
                        help='Build train/val/test splits from flat directory')
    parser.add_argument('--source', type=str,
                        help='Source directory with all images (for --build_splits)')
    parser.add_argument('--output', type=str, default='./Teeth_Dataset',
                        help='Output directory for splits (default: ./Teeth_Dataset)')
    
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='Training split ratio (default: 0.7)')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='Validation split ratio (default: 0.15)')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                        help='Testing split ratio (default: 0.15)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    if args.check:
        if not args.root:
            parser.error("--check requires --root")
        root_path = Path(args.root)
        if not root_path.exists():
            print(f"❌ ERROR: Root directory not found: {root_path}")
            return
        check_dataset(root_path)
    
    elif args.build_splits:
        if not args.source:
            parser.error("--build_splits requires --source")
        source_path = Path(args.source)
        output_path = Path(args.output)
        
        if not source_path.exists():
            print(f"❌ ERROR: Source directory not found: {source_path}")
            return
        
        build_splits(
            source_path, 
            output_path,
            args.train_ratio,
            args.val_ratio,
            args.test_ratio,
            args.seed
        )
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

import pandas as pd
from datasets import load_dataset

# 1. Load DESI DR1 data from Hugging Face (Bright Galaxy Survey subset, 5 million entries)
print("Loading dataset from Hugging Face...")
ds = load_dataset("juliensimon/desi-dr1-redshifts", split="train")
df = ds.to_pandas()

# 2. Filter galaxies (spectype column)
galaxies = df[df['spectype'] == 'GALAXY'].copy()

# 3. Simulate selecting a "small sample" (e.g., first 2000 entries)
# Note: This dataset lacks the Healpix column, so sampling by sky region is not possible
# You can instead filter by a rough coordinate range, or just take a random sample
sample = galaxies.sample(n=2000, random_state=42)

# 4. Build image URL (still using Legacy Survey viewer link)
# To avoid timeouts caused by directly opening the link, just save the URL in the CSV; don't access it in the script
def make_cutout_url(ra, dec, size=256):
    return f"https://www.legacysurvey.org/viewer/jpeg-cutout?ra={ra}&dec={dec}&layer=ls-dr10&size={size}"

sample['image_url'] = sample.apply(
    lambda row: make_cutout_url(row['ra'], row['dec']), 
    axis=1
)

# 5. Organize and save
output = sample[['ra', 'dec', 'redshift', 'spectype', 'image_url']].copy()
output.columns = ['RA', 'Dec', 'redshift', 'object_type', 'image_url']
output.to_csv("desi_galaxy_sample_hf.csv", index=False)

print(f"Saved {len(output)} galaxies to desi_galaxy_sample_hf.csv")
print(output.head())


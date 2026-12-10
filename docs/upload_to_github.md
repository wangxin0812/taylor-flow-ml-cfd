# Upload this repository to GitHub

Extract the delivery ZIP first. Upload the **contents** of the
`taylor-flow-ml-cfd` folder, so that `README.md`, `src/`, `data/` and `models/`
are at the repository root. Do not upload the delivery ZIP as the source tree.

## GitHub Desktop (convenient for many image files)

1. Create a local repository named `taylor-flow-ml-cfd` in GitHub Desktop.
2. Copy the extracted repository contents into its local folder.
3. Review the changed files, commit them and publish the repository to your
   account. Choose public visibility if it is intended as the openly accessible
   archive cited in the manuscript.
4. Copy the actual repository URL into the manuscript. A release/version can
   later be archived in a DOI-issuing repository.

## Git command line

For a new empty GitHub repository, run the following from the extracted folder,
replacing the example URL with your actual repository URL:

```bash
git init -b main
git add .
git commit -m "Add Taylor-flow datasets, models and VOF figures"
git remote add origin https://github.com/YOUR_USERNAME/taylor-flow-ml-cfd.git
git push -u origin main
```

If uploading through the browser, GitHub limits each upload to 100 files and
each file to 25 MiB. The contents here are individually below that size limit,
but the complete repository has more than 100 files. Upload in folder batches
or use GitHub Desktop/Git. The official limits are documented at:
https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository

This delivery has not created or published an online repository.

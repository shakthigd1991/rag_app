import boto3

from langchain_core.documents import Document

from config import (
    S3_BUCKET,
    S3_PREFIX
)

s3_client = boto3.client("s3")


def list_markdown_files():

    paginator = s3_client.get_paginator(
        "list_objects_v2"
    )

    pages = paginator.paginate(
        Bucket=S3_BUCKET,
        Prefix=S3_PREFIX
    )

    files = []

    for page in pages:

        for obj in page.get("Contents", []):

            key = obj["Key"]

            if key.lower().endswith(".md"):

                files.append({
                    "key": key,
                    "etag": obj["ETag"],
                    "size": obj["Size"]
                })

    return files


def load_markdown_from_s3(key):

    response = s3_client.get_object(
        Bucket=S3_BUCKET,
        Key=key
    )

    content = response["Body"].read().decode(
        "utf-8"
    )

    document = Document(
        page_content=content,
        metadata={
            "file_name": key.split("/")[-1],
            "source": f"s3://{S3_BUCKET}/{key}",
            "s3_key": key,
            "bucket": S3_BUCKET
        }
    )

    return document
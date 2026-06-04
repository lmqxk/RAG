"""
Milvus 管理工具
================
创建/查看/删除 Milvus collection，管理索引参数。

用法:
    python scripts/milvus_setup.py status                  # 查看 Milvus 状态和所有 collection
    python scripts/milvus_setup.py create                  # 创建 engineering_docs collection
    python scripts/milvus_setup.py create --collection my_docs --dim 768  # 自定义
    python scripts/milvus_setup.py list                    # 列出所有 collections
    python scripts/milvus_setup.py drop --force            # 删除 engineering_docs
    python scripts/milvus_setup.py rebuild                 # 删除并重建 (带索引)
    python scripts/milvus_setup.py import                  # 从 FAISS 导入数据
"""
import argparse
import sys
import time

# ─── 默认配置 (与 vector_store.py 保持一致) ───
DEFAULT_HOST = "localhost"
DEFAULT_PORT = "19530"
DEFAULT_COLLECTION = "engineering_docs"
DEFAULT_DIM = 1024  # BGE-M3 输出维度


def connect(host: str, port: str):
    """连接 Milvus 并返回别名"""
    from pymilvus import connections
    alias = "default"
    connections.connect(alias=alias, host=host, port=port)
    print(f"  ✅ 已连接 Milvus ({host}:{port})")
    return alias


def cmd_status(args):
    from pymilvus import utility
    connect(args.host, args.port)

    print(f"\n  Milvus 状态")
    print(f"  {'─'*40}")
    ver = utility.get_server_version()
    print(f"  版本: {ver}")

    loading = utility.loading_progress(DEFAULT_COLLECTION)
    print(f"  loading_progress: {loading}")

    collections = utility.list_collections()
    print(f"\n  Collections ({len(collections)}):")
    if not collections:
        print("    (空)")
    for name in collections:
        has_index = utility.has_index(name)
        stats = utility.collection_stats(name)
        status = "✅" if has_index else "⚠️ 无索引"
        print(f"    {status}  {name:30s} {stats}")


def cmd_list(args):
    from pymilvus import utility
    connect(args.host, args.port)
    collections = utility.list_collections()
    print(f"\n  Collections:")
    for name in collections:
        print(f"    - {name}")


def cmd_create(args):
    from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility

    dim = args.dim
    collection_name = args.collection

    connect(args.host, args.port)

    if utility.has_collection(collection_name):
        print(f"  ⚠️  collection '{collection_name}' 已存在")
        if not args.force:
            print(f"  使用 --force 覆盖重建")
            return
        utility.drop_collection(collection_name)
        print(f"  🗑️  已删除旧 collection")

    # Schema: 与 VectorStoreManager 生成的 schema 一致
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="doc_category", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="filename", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="chunk_id", dtype=DataType.INT64),
    ]
    schema = CollectionSchema(fields, description=f"RAG: {collection_name}")
    collection = Collection(name=collection_name, schema=schema)
    print(f"  ✅ 已创建 collection '{collection_name}' (dim={dim})")

    # 创建索引
    index_params = {
        "metric_type": "IP",          # 内积 (配合 normalize_embeddings=True)
        "index_type": "IVF_FLAT",
        "params": {"nlist": 1024},
    }
    collection.create_index(field_name="vector", index_params=index_params)
    print(f"  ✅ 已创建向量索引 (IVF_FLAT, nlist=1024, metric=IP)")

    collection.load()
    print(f"  ✅ collection 已加载到内存")


def cmd_drop(args):
    from pymilvus import utility
    connect(args.host, args.port)
    if not utility.has_collection(args.collection):
        print(f"  ⚠️  collection '{args.collection}' 不存在")
        return
    if not args.force:
        print(f"  使用 --force 确认删除")
        return
    utility.drop_collection(args.collection)
    print(f"  🗑️  已删除 collection '{args.collection}'")


def cmd_rebuild(args):
    print(f"  重建 collection '{args.collection}'...")
    # drop
    args.force = True
    cmd_drop(args)
    # create
    cmd_create(args)
    print(f"  ✅ 重建完成")


def cmd_import(args):
    """从本地 FAISS index 导入数据到 Milvus (实验性)"""
    from pymilvus import Collection, utility
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    connect(args.host, args.port)

    # 加载 FAISS
    store_dir = args.faiss_dir
    if not (Path(store_dir) / "index.faiss").exists():
        print(f"  ❌ FAISS 索引不存在: {store_dir}")
        return

    print(f"  加载 FAISS 索引: {store_dir}...")
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = FAISS.load_local(store_dir, embeddings, allow_dangerous_deserialization=True)

    # 读取所有文档
    docs = list(vector_store.docstore._dict.values())
    print(f"  从 FAISS 读取到 {len(docs)} 个文档")

    if not docs:
        print(f"  ⚠️  FAISS 索引为空")
        return

    # 写入 Milvus
    collection_name = args.collection
    if utility.has_collection(collection_name) and not args.force:
        print(f"  ⚠️  collection '{collection_name}' 已存在，使用 --force 覆盖")
        return

    from langchain_community.vectorstores import Milvus
    milvus_store = Milvus.from_documents(
        docs,
        embeddings,
        collection_name=collection_name,
        connection_args={"host": args.host, "port": args.port},
    )
    print(f"  ✅ 已导入 {len(docs)} 条记录到 Milvus '{collection_name}'")


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Milvus 管理工具")
    parser.add_argument("command", choices=["status", "list", "create", "drop", "rebuild", "import"],
                        help="操作命令")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM, help="向量维度 (默认 1024)")
    parser.add_argument("--faiss-dir", default="./faiss_index", help="FAISS 索引目录 (import 用)")
    parser.add_argument("--force", action="store_true", help="确认危险操作")

    args = parser.parse_args()

    cmds = {
        "status": cmd_status,
        "list": cmd_list,
        "create": cmd_create,
        "drop": cmd_drop,
        "rebuild": cmd_rebuild,
        "import": cmd_import,
    }

    fn = cmds.get(args.command)
    if fn:
        fn(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

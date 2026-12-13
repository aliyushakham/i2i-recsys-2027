"""Repartition all past interactions, including context from unavailable items."""

from pathlib import Path
import duckdb


def partition(data, cache):
    if (cache / "world.done").is_file():
        return
    db = duckdb.connect()
    db.execute("set threads=2")
    db.execute("set memory_limit='1500MB'")
    db.execute("set preserve_insertion_order=false")
    db.execute("set temp_directory=?", [str(cache / "spill_world")])
    db.from_parquet(str(data / "history.parquet")).create_view("history")
    db.from_parquet(str(data / "catalog.parquet")).create_view("catalog")
    dest = str(cache / "world").replace("'", "''")
    db.execute(f"""copy (select *,hash(microcat_id,region_id)%96 as part from (
        select h.user_id,h.item_id,coalesce(c.microcat_id,h.microcat_id) microcat_id,
        coalesce(c.region_id,h.region_id) region_id,
        (event_time_offset_us//1000000)::int t,
        (case event_type when 'view' then 0 when 'favorite' then 1 else 2 end)::tinyint kind
        from history h left join catalog c using(item_id))) to '{dest}' (format parquet, partition_by(part),overwrite_or_ignore)""")
    db.close()
    (cache / "world.done").touch()


if __name__ == "__main__":
    import sys

    partition(Path(sys.argv[1]), Path(sys.argv[2]))

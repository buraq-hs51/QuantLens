"""
Spark Job Manager - Submit and manage Spark SQL jobs on Kubernetes.

Supports:
1. Local Spark (for development)
2. Kubernetes with Kind (for local K8s testing)
3. Production Kubernetes cluster
"""

import os
import json
import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum
from pathlib import Path
import subprocess
import tempfile

logger = logging.getLogger(__name__)


class SparkMode(Enum):
    """Spark execution mode."""
    LOCAL = "local"           # Local Spark for dev
    KUBERNETES = "kubernetes" # K8s cluster
    DOCKER = "docker"         # Docker container


class JobStatus(Enum):
    """Spark job status."""
    PENDING = "pending"
    SUBMITTED = "submitted"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SparkJobConfig:
    """Configuration for Spark job."""
    
    # Mode
    mode: SparkMode = SparkMode.LOCAL
    
    # Spark settings
    master_url: str = "local[*]"
    app_name: str = "NL2SQL-Query"
    
    # Resources
    driver_memory: str = "1g"
    executor_memory: str = "1g"
    executor_cores: int = 1
    num_executors: int = 1
    
    # Kubernetes specific
    k8s_namespace: str = "spark"
    k8s_service_account: str = "spark"
    k8s_image: str = "bitnami/spark:3.5"
    
    # Data source
    data_source: str = "duckdb"  # duckdb, postgres, parquet
    data_path: Optional[str] = None
    
    # Timeouts
    timeout_seconds: int = 300
    
    @classmethod
    def for_local(cls, data_path: str) -> "SparkJobConfig":
        return cls(
            mode=SparkMode.LOCAL,
            master_url="local[*]",
            data_path=data_path,
        )
    
    @classmethod
    def for_kubernetes(
        cls,
        k8s_master: str = "k8s://https://kubernetes.default.svc:443",
        namespace: str = "spark",
    ) -> "SparkJobConfig":
        return cls(
            mode=SparkMode.KUBERNETES,
            master_url=k8s_master,
            k8s_namespace=namespace,
        )


@dataclass
class SparkJobResult:
    """Result of Spark job execution."""
    
    job_id: str
    status: JobStatus
    sql: str
    data: List[Dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    columns: List[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
    error: Optional[str] = None
    spark_app_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "sql": self.sql,
            "data": self.data,
            "row_count": self.row_count,
            "columns": self.columns,
            "execution_time_ms": self.execution_time_ms,
            "error": self.error,
            "spark_app_id": self.spark_app_id,
        }


class LocalSparkExecutor:
    """
    Execute Spark SQL locally using PySpark.
    Best for development and testing.
    """
    
    def __init__(self, config: SparkJobConfig):
        self.config = config
        self._spark = None
        self._job_counter = 0
    
    def _get_spark(self):
        """Get or create Spark session."""
        if self._spark is not None:
            return self._spark
        
        try:
            from pyspark.sql import SparkSession
        except ImportError:
            raise ImportError("pyspark required: pip install pyspark")
        
        builder = SparkSession.builder \
            .appName(self.config.app_name) \
            .master(self.config.master_url) \
            .config("spark.driver.memory", self.config.driver_memory) \
            .config("spark.executor.memory", self.config.executor_memory) \
            .config("spark.sql.adaptive.enabled", "true")
        
        self._spark = builder.getOrCreate()
        
        # Register DuckDB tables as Spark views if data path provided
        if self.config.data_path:
            self._load_duckdb_tables()
        
        return self._spark
    
    def _load_duckdb_tables(self):
        """Load DuckDB tables into Spark as views."""
        import duckdb
        
        conn = duckdb.connect(self.config.data_path, read_only=True)
        tables = conn.execute("SHOW TABLES").fetchall()
        
        for (table_name,) in tables:
            # Export to pandas and create Spark DataFrame
            df = conn.execute(f"SELECT * FROM {table_name}").fetchdf()
            spark_df = self._spark.createDataFrame(df)
            spark_df.createOrReplaceTempView(table_name)
            logger.info(f"Loaded table {table_name} with {len(df)} rows")
        
        conn.close()
    
    def _generate_job_id(self) -> str:
        """Generate unique job ID."""
        import time
        self._job_counter += 1
        return f"spark_local_{int(time.time())}_{self._job_counter}"
    
    async def execute(self, sql: str) -> SparkJobResult:
        """Execute SQL on local Spark."""
        import time
        
        job_id = self._generate_job_id()
        start_time = time.perf_counter()
        
        logger.info(f"[{job_id}] Executing SQL: {sql[:100]}...")
        
        try:
            spark = self._get_spark()
            
            # Execute SQL
            df = spark.sql(sql)
            
            # Collect results
            rows = df.collect()
            columns = df.columns
            
            data = [row.asDict() for row in rows]
            
            # Serialize dates
            for row in data:
                for k, v in row.items():
                    if hasattr(v, 'isoformat'):
                        row[k] = v.isoformat()
            
            execution_time = (time.perf_counter() - start_time) * 1000
            
            logger.info(f"[{job_id}] Completed: {len(data)} rows in {execution_time:.2f}ms")
            
            return SparkJobResult(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                sql=sql,
                data=data,
                row_count=len(data),
                columns=columns,
                execution_time_ms=execution_time,
                spark_app_id=spark.sparkContext.applicationId,
            )
            
        except Exception as e:
            logger.error(f"[{job_id}] Failed: {e}")
            return SparkJobResult(
                job_id=job_id,
                status=JobStatus.FAILED,
                sql=sql,
                error=str(e),
                execution_time_ms=(time.perf_counter() - start_time) * 1000,
            )
    
    def stop(self):
        """Stop Spark session."""
        if self._spark:
            self._spark.stop()
            self._spark = None


class KubernetesSparkSubmitter:
    """
    Submit Spark jobs to Kubernetes cluster.
    
    Requires:
    1. kubectl configured
    2. Spark operator installed (optional) or spark-submit available
    3. Kind cluster for local testing
    """
    
    def __init__(self, config: SparkJobConfig):
        self.config = config
        self._job_counter = 0
    
    def _generate_job_id(self) -> str:
        import time
        self._job_counter += 1
        return f"spark_k8s_{int(time.time())}_{self._job_counter}"
    
    async def submit(self, sql: str) -> SparkJobResult:
        """Submit Spark SQL job to Kubernetes."""
        import time
        
        job_id = self._generate_job_id()
        start_time = time.perf_counter()
        
        logger.info(f"[{job_id}] Submitting to K8s: {sql[:100]}...")
        
        try:
            # Create job manifest
            manifest = self._create_job_manifest(job_id, sql)
            
            # Submit to Kubernetes
            result = await self._kubectl_apply(manifest)
            
            if not result:
                raise RuntimeError("Failed to submit job")
            
            # Wait for completion
            output = await self._wait_for_completion(job_id)
            
            execution_time = (time.perf_counter() - start_time) * 1000
            
            # Parse output
            data = json.loads(output) if output else []
            
            return SparkJobResult(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                sql=sql,
                data=data,
                row_count=len(data),
                execution_time_ms=execution_time,
            )
            
        except Exception as e:
            logger.error(f"[{job_id}] K8s submission failed: {e}")
            return SparkJobResult(
                job_id=job_id,
                status=JobStatus.FAILED,
                sql=sql,
                error=str(e),
                execution_time_ms=(time.perf_counter() - start_time) * 1000,
            )
    
    def _create_job_manifest(self, job_id: str, sql: str) -> Dict[str, Any]:
        """Create Kubernetes SparkApplication manifest."""
        return {
            "apiVersion": "sparkoperator.k8s.io/v1beta2",
            "kind": "SparkApplication",
            "metadata": {
                "name": job_id,
                "namespace": self.config.k8s_namespace,
            },
            "spec": {
                "type": "Python",
                "mode": "cluster",
                "image": self.config.k8s_image,
                "mainApplicationFile": "local:///opt/spark/work-dir/sql_executor.py",
                "arguments": [sql],
                "sparkVersion": "3.5.0",
                "driver": {
                    "cores": 1,
                    "memory": self.config.driver_memory,
                    "serviceAccount": self.config.k8s_service_account,
                },
                "executor": {
                    "cores": self.config.executor_cores,
                    "instances": self.config.num_executors,
                    "memory": self.config.executor_memory,
                },
            }
        }
    
    async def _kubectl_apply(self, manifest: Dict[str, Any]) -> bool:
        """Apply manifest using kubectl."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            import yaml
            yaml.dump(manifest, f)
            f.flush()
            
            try:
                proc = await asyncio.create_subprocess_exec(
                    "kubectl", "apply", "-f", f.name,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await proc.communicate()
                
                if proc.returncode != 0:
                    logger.error(f"kubectl apply failed: {stderr.decode()}")
                    return False
                
                return True
            finally:
                os.unlink(f.name)
    
    async def _wait_for_completion(
        self,
        job_id: str,
        poll_interval: int = 2,
    ) -> Optional[str]:
        """Wait for Spark job to complete and get output."""
        deadline = asyncio.get_event_loop().time() + self.config.timeout_seconds
        
        while asyncio.get_event_loop().time() < deadline:
            # Check job status
            proc = await asyncio.create_subprocess_exec(
                "kubectl", "get", "sparkapplication", job_id,
                "-n", self.config.k8s_namespace,
                "-o", "jsonpath={.status.applicationState.state}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            status = stdout.decode().strip()
            
            if status == "COMPLETED":
                # Get logs
                proc = await asyncio.create_subprocess_exec(
                    "kubectl", "logs",
                    f"{job_id}-driver",
                    "-n", self.config.k8s_namespace,
                    stdout=asyncio.subprocess.PIPE,
                )
                stdout, _ = await proc.communicate()
                return stdout.decode()
            
            elif status == "FAILED":
                raise RuntimeError("Spark job failed")
            
            await asyncio.sleep(poll_interval)
        
        raise TimeoutError(f"Job {job_id} timed out")


class SparkJobManager:
    """
    Unified interface for Spark job submission.
    Automatically selects appropriate executor based on config.
    """
    
    def __init__(self, config: Optional[SparkJobConfig] = None):
        self.config = config or SparkJobConfig.for_local(
            data_path=os.getenv("DUCKDB_PATH", "data/warehouse.duckdb")
        )
        self._executor = None
    
    def _get_executor(self):
        """Get appropriate executor based on mode."""
        if self._executor is not None:
            return self._executor
        
        if self.config.mode == SparkMode.LOCAL:
            self._executor = LocalSparkExecutor(self.config)
        elif self.config.mode == SparkMode.KUBERNETES:
            self._executor = KubernetesSparkSubmitter(self.config)
        else:
            raise ValueError(f"Unsupported mode: {self.config.mode}")
        
        return self._executor
    
    async def execute_sql(self, sql: str) -> SparkJobResult:
        """Execute SQL query."""
        executor = self._get_executor()
        
        if isinstance(executor, LocalSparkExecutor):
            return await executor.execute(sql)
        elif isinstance(executor, KubernetesSparkSubmitter):
            return await executor.submit(sql)
        else:
            raise RuntimeError("Unknown executor type")
    
    async def health_check(self) -> Dict[str, Any]:
        """Check Spark availability."""
        try:
            if self.config.mode == SparkMode.LOCAL:
                # Try to create Spark session
                executor = self._get_executor()
                spark = executor._get_spark()
                return {
                    "status": "healthy",
                    "mode": "local",
                    "app_id": spark.sparkContext.applicationId,
                }
            elif self.config.mode == SparkMode.KUBERNETES:
                # Check kubectl access
                proc = await asyncio.create_subprocess_exec(
                    "kubectl", "cluster-info",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, _ = await proc.communicate()
                
                if proc.returncode == 0:
                    return {
                        "status": "healthy",
                        "mode": "kubernetes",
                        "cluster": stdout.decode()[:100],
                    }
                else:
                    return {"status": "unhealthy", "error": "kubectl not configured"}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}
    
    def stop(self):
        """Stop executor."""
        if self._executor and hasattr(self._executor, 'stop'):
            self._executor.stop()

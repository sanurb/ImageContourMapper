"""
Caching system for processing results.

This module provides in-memory caching of processing results to improve
UI responsiveness by avoiding redundant computations.
"""

import hashlib
import time
from typing import Any, Dict, Optional, Tuple

from ..io.image_io import get_image_hash
from ..types import CacheKey, ImageArray, ProcessingParams, ProcessingResult


class ProcessingCache:
    """
    In-memory cache for processing results with LRU eviction.

    Caches complete processing results keyed by image hash and parameters
    to avoid recomputation when parameters haven't changed.
    """

    def __init__(self, max_size: int = 100) -> None:
        """
        Initialize cache with maximum size.

        Args:
            max_size: Maximum number of entries to cache
        """
        self.max_size = max_size
        self._cache: Dict[CacheKey, Tuple[ProcessingResult, float]] = {}
        self._access_times: Dict[CacheKey, float] = {}

    def get(self, key: CacheKey) -> Optional[ProcessingResult]:
        """
        Get cached result for key.

        Args:
            key: Cache key

        Returns:
            Cached processing result or None if not found
        """
        if key in self._cache:
            # Update access time for LRU
            self._access_times[key] = time.time()
            result, _ = self._cache[key]
            return result
        return None

    def set(self, key: CacheKey, result: ProcessingResult) -> None:
        """
        Store result in cache.

        Args:
            key: Cache key
            result: Processing result to cache
        """
        current_time = time.time()

        # If cache is full, remove least recently used item
        if len(self._cache) >= self.max_size and key not in self._cache:
            self._evict_lru()

        # Store result with timestamp
        self._cache[key] = (result, current_time)
        self._access_times[key] = current_time

    def clear(self) -> None:
        """Clear all cached results."""
        self._cache.clear()
        self._access_times.clear()

    def remove(self, key: CacheKey) -> bool:
        """
        Remove specific key from cache.

        Args:
            key: Cache key to remove

        Returns:
            True if key was found and removed, False otherwise
        """
        if key in self._cache:
            del self._cache[key]
            del self._access_times[key]
            return True
        return False

    def size(self) -> int:
        """Get current cache size."""
        return len(self._cache)

    def stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        if not self._cache:
            return {
                "size": 0,
                "max_size": self.max_size,
                "oldest_entry": None,
                "newest_entry": None,
                "memory_estimate_mb": 0.0,
            }

        access_times = list(self._access_times.values())
        oldest_time = min(access_times)
        newest_time = max(access_times)

        # Rough memory estimate (very approximate)
        # Assume each result takes ~10MB on average
        memory_estimate_mb = len(self._cache) * 10.0

        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "oldest_entry": oldest_time,
            "newest_entry": newest_time,
            "memory_estimate_mb": memory_estimate_mb,
        }

    def _evict_lru(self) -> None:
        """Remove least recently used item from cache."""
        if not self._access_times:
            return

        # Find key with oldest access time
        lru_key = min(self._access_times.keys(), key=lambda k: self._access_times[k])

        # Remove from both dictionaries
        del self._cache[lru_key]
        del self._access_times[lru_key]


def make_cache_key(image: ImageArray, params: ProcessingParams) -> CacheKey:
    """
    Create cache key from image and parameters.

    Args:
        image: Input image array
        params: Processing parameters

    Returns:
        Cache key tuple
    """
    # Get image hash
    image_hash = get_image_hash(image)

    # Get parameter tuple
    params_tuple = params.to_cache_key()

    return (image_hash, params_tuple)


def make_cache_key_from_hash(image_hash: str, params: ProcessingParams) -> CacheKey:
    """
    Create cache key from image hash and parameters.

    Args:
        image_hash: Pre-computed image hash
        params: Processing parameters

    Returns:
        Cache key tuple
    """
    params_tuple = params.to_cache_key()
    return (image_hash, params_tuple)


class CacheManager:
    """
    Higher-level cache management with multiple cache instances.

    Manages separate caches for different types of processing results
    and provides coordinated cache operations.
    """

    def __init__(self, max_size: int = 100) -> None:
        """
        Initialize cache manager.

        Args:
            max_size: Maximum size for each cache
        """
        self.max_size = max_size

        # Separate caches for different processing stages
        self.full_processing_cache = ProcessingCache(max_size)
        self.preview_cache = ProcessingCache(max_size // 2)  # Smaller cache for previews

        # Statistics
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get_full_result(self, key: CacheKey) -> Optional[ProcessingResult]:
        """Get full processing result from cache."""
        result = self.full_processing_cache.get(key)
        if result is not None:
            self._hits += 1
        else:
            self._misses += 1
        return result

    def set_full_result(self, key: CacheKey, result: ProcessingResult) -> None:
        """Store full processing result in cache."""
        self.full_processing_cache.set(key, result)

    def get_preview_result(self, key: CacheKey) -> Optional[ProcessingResult]:
        """Get preview processing result from cache."""
        result = self.preview_cache.get(key)
        if result is not None:
            self._hits += 1
        else:
            self._misses += 1
        return result

    def set_preview_result(self, key: CacheKey, result: ProcessingResult) -> None:
        """Store preview processing result in cache."""
        self.preview_cache.set(key, result)

    def clear_all(self) -> None:
        """Clear all caches."""
        self.full_processing_cache.clear()
        self.preview_cache.clear()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def invalidate_image(self, image_hash: str) -> int:
        """
        Invalidate all cache entries for a specific image.

        Args:
            image_hash: Hash of image to invalidate

        Returns:
            Number of entries removed
        """
        removed_count = 0

        # Find and remove entries with matching image hash
        for cache in [self.full_processing_cache, self.preview_cache]:
            keys_to_remove = [
                key for key in cache._cache.keys()
                if key[0] == image_hash
            ]

            for key in keys_to_remove:
                cache.remove(key)
                removed_count += 1

        return removed_count

    def stats(self) -> Dict[str, Any]:
        """
        Get comprehensive cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        full_stats = self.full_processing_cache.stats()
        preview_stats = self.preview_cache.stats()

        hit_rate = self._hits / (self._hits + self._misses) if (self._hits + self._misses) > 0 else 0.0

        return {
            "hit_rate": hit_rate,
            "total_hits": self._hits,
            "total_misses": self._misses,
            "total_requests": self._hits + self._misses,
            "full_cache": full_stats,
            "preview_cache": preview_stats,
            "total_memory_estimate_mb": full_stats["memory_estimate_mb"] + preview_stats["memory_estimate_mb"],
        }


# Global cache manager instance
_global_cache_manager: Optional[CacheManager] = None


def get_global_cache() -> CacheManager:
    """
    Get global cache manager instance.

    Returns:
        Global cache manager
    """
    global _global_cache_manager
    if _global_cache_manager is None:
        from ..constants import CACHE_MAX_SIZE
        _global_cache_manager = CacheManager(CACHE_MAX_SIZE)
    return _global_cache_manager


def clear_global_cache() -> None:
    """Clear global cache."""
    global _global_cache_manager
    if _global_cache_manager is not None:
        _global_cache_manager.clear_all()


def get_cache_stats() -> Dict[str, Any]:
    """
    Get global cache statistics.

    Returns:
        Cache statistics dictionary
    """
    return get_global_cache().stats()

/*
 * Batching of Vulkan command recording on the PE side of winevulkan.
 *
 * Every PE -> Unix transition costs two kernel calls on macOS (the TSD base
 * is switched around each Unix call). Command-heavy games such as D3D9 titles
 * on DXVK spend most of their submission thread in those transitions. Here,
 * simple command-recording calls are appended to a per-thread buffer and
 * replayed in one Unix call. Any other winevulkan call made by the same
 * thread flushes the buffer first, so the order of Vulkan calls as seen by
 * the driver is unchanged.
 */

#include "vulkan_loader.h"

WINE_DEFAULT_DEBUG_CHANNEL(vulkan);

#define BATCH_CAPACITY (512 * 1024)

struct wine_vk_batch
{
    uint32_t used;
    uint32_t count;
    char *data;
};

static DWORD batch_tls = TLS_OUT_OF_INDEXES;
static BOOL batch_enabled = TRUE;

static inline struct wine_vk_batch *batch_get(void)
{
    if (batch_tls >= ARRAY_SIZE(NtCurrentTeb()->TlsSlots)) return NULL;
    return NtCurrentTeb()->TlsSlots[batch_tls];
}

void wine_vk_batch_init(void)
{
    char buf[8];
    DWORD len = GetEnvironmentVariableA("WINE_VK_BATCH", buf, sizeof(buf));
    if (len && len < sizeof(buf) && buf[0] == '0') batch_enabled = FALSE;
    if (!batch_enabled) return;
    batch_tls = TlsAlloc();
    if (batch_tls >= ARRAY_SIZE(NtCurrentTeb()->TlsSlots))
    {
        if (batch_tls != TLS_OUT_OF_INDEXES) TlsFree(batch_tls);
        batch_tls = TLS_OUT_OF_INDEXES;
        batch_enabled = FALSE;
    }
}

void wine_vk_batch_flush_slow(struct wine_vk_batch *b)
{
    struct wine_batch_params params;
    if (!b->used) return;
    params.data = b->data;
    params.size = b->used;
    b->used = 0;
    b->count = 0;
    WINE_UNIX_CALL(unix_wine_batch, &params);
}

void wine_vk_batch_flush(void)
{
    struct wine_vk_batch *b = batch_get();
    if (b && b->used) wine_vk_batch_flush_slow(b);
}

static struct wine_vk_batch *batch_create(void)
{
    struct wine_vk_batch *b;
    if (!batch_enabled) return NULL;
    if (!(b = calloc(1, sizeof(*b)))) return NULL;
    if (!(b->data = malloc(BATCH_CAPACITY))) { free(b); return NULL; }
    NtCurrentTeb()->TlsSlots[batch_tls] = b;
    return b;
}

/* Reserves a record for a Unix call; params get params_size bytes, followed by
 * extra bytes for copied arrays. Returns NULL if the call must go directly. */
void *wine_vk_batch_reserve(unsigned int code, uint32_t params_size, uint32_t extra, char **extra_out)
{
    struct wine_vk_batch *b = batch_get();
    uint32_t psize = (params_size + 7) & ~7u;
    uint32_t len = 8 + psize + ((extra + 7) & ~7u);
    char *rec;

    if (!b && !(b = batch_create())) return NULL;
    if (len > BATCH_CAPACITY / 4) { wine_vk_batch_flush_slow(b); return NULL; }
    if (b->used + len > BATCH_CAPACITY) wine_vk_batch_flush_slow(b);

    rec = b->data + b->used;
    ((uint32_t *)rec)[0] = code;
    ((uint32_t *)rec)[1] = len;
    b->used += len;
    b->count++;
    if (extra_out) *extra_out = rec + 8 + psize;
    return rec + 8;
}

BOOL wine_vk_batch_simple(unsigned int code, const void *params, uint32_t size)
{
    void *rec = wine_vk_batch_reserve(code, size, 0, NULL);
    if (!rec) return FALSE;
    memcpy(rec, params, size);
    return TRUE;
}

/* Descriptor update template data sizes, needed to copy pData. */

#define TEMPLATE_SLOTS 8192

struct template_size
{
    uint64_t handle;
    uint32_t size;
};

static struct template_size template_sizes[TEMPLATE_SLOTS];
static SRWLOCK template_lock = SRWLOCK_INIT;

static inline uint32_t template_hash(uint64_t h)
{
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (uint32_t)h & (TEMPLATE_SLOTS - 1);
}

static uint32_t descriptor_data_size(VkDescriptorType type)
{
    switch (type)
    {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        return sizeof(VkDescriptorImageInfo);
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        return sizeof(VkDescriptorBufferInfo);
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        return sizeof(VkBufferView);
    default:
        return 0; /* unknown or variable-size: never batch */
    }
}

void wine_vk_batch_template_created(const VkDescriptorUpdateTemplateCreateInfo *info, VkDescriptorUpdateTemplate handle)
{
    uint32_t i, size = 0, slot;

    if (!batch_enabled || !handle) return;
    for (i = 0; i < info->descriptorUpdateEntryCount; i++)
    {
        const VkDescriptorUpdateTemplateEntry *e = &info->pDescriptorUpdateEntries[i];
        uint32_t elem = descriptor_data_size(e->descriptorType), end;
        if (!elem) return;
        if (!e->descriptorCount) continue;
        end = e->offset + e->stride * (e->descriptorCount - 1) + elem;
        if (end > size) size = end;
    }
    if (!size) return;

    AcquireSRWLockExclusive(&template_lock);
    for (slot = template_hash(handle), i = 0; i < TEMPLATE_SLOTS; i++, slot = (slot + 1) & (TEMPLATE_SLOTS - 1))
    {
        if (!template_sizes[slot].handle || template_sizes[slot].handle == (uint64_t)handle)
        {
            template_sizes[slot].handle = handle;
            template_sizes[slot].size = size;
            break;
        }
    }
    ReleaseSRWLockExclusive(&template_lock);
}

void wine_vk_batch_template_destroyed(VkDescriptorUpdateTemplate handle)
{
    uint32_t i, slot;
    if (!batch_enabled || !handle) return;
    AcquireSRWLockExclusive(&template_lock);
    for (slot = template_hash(handle), i = 0; i < TEMPLATE_SLOTS; i++, slot = (slot + 1) & (TEMPLATE_SLOTS - 1))
    {
        if (!template_sizes[slot].handle) break;
        /* Keep the probe chain intact: mark as an entry that never batches. */
        if (template_sizes[slot].handle == (uint64_t)handle) { template_sizes[slot].size = 0; break; }
    }
    ReleaseSRWLockExclusive(&template_lock);
}

static uint32_t template_lookup(VkDescriptorUpdateTemplate handle)
{
    uint32_t i, slot, size = 0;
    AcquireSRWLockShared(&template_lock);
    for (slot = template_hash(handle), i = 0; i < TEMPLATE_SLOTS; i++, slot = (slot + 1) & (TEMPLATE_SLOTS - 1))
    {
        if (!template_sizes[slot].handle) break;
        if (template_sizes[slot].handle == (uint64_t)handle) { size = template_sizes[slot].size; break; }
    }
    ReleaseSRWLockShared(&template_lock);
    return size;
}

/* Commands with pointer arguments: copy the arrays into the batch record. */

#define COPY_ARRAY(field, count, type) \
    do { if (params->field) { size_t n_ = (size_t)(count) * sizeof(type); memcpy(extra, params->field, n_); rec->field = (void *)extra; extra += (n_ + 7) & ~(size_t)7; } } while (0)
#define ARRAY_BYTES(field, count, type) \
    (params->field ? (((size_t)(count) * sizeof(type) + 7) & ~(size_t)7) : 0)

BOOL wine_vk_batch_vkCmdBindVertexBuffers(struct vkCmdBindVertexBuffers_params *params)
{
    uint32_t n = params->bindingCount;
    char *extra;
    struct vkCmdBindVertexBuffers_params *rec = wine_vk_batch_reserve(unix_vkCmdBindVertexBuffers, sizeof(*params),
            ARRAY_BYTES(pBuffers, n, VkBuffer) + ARRAY_BYTES(pOffsets, n, VkDeviceSize), &extra);
    if (!rec) return FALSE;
    *rec = *params;
    COPY_ARRAY(pBuffers, n, VkBuffer);
    COPY_ARRAY(pOffsets, n, VkDeviceSize);
    return TRUE;
}

BOOL wine_vk_batch_vkCmdBindVertexBuffers2(unsigned int code, struct vkCmdBindVertexBuffers2_params *params)
{
    uint32_t n = params->bindingCount;
    char *extra;
    struct vkCmdBindVertexBuffers2_params *rec = wine_vk_batch_reserve(code, sizeof(*params),
            ARRAY_BYTES(pBuffers, n, VkBuffer) + ARRAY_BYTES(pOffsets, n, VkDeviceSize)
            + ARRAY_BYTES(pSizes, n, VkDeviceSize) + ARRAY_BYTES(pStrides, n, VkDeviceSize), &extra);
    if (!rec) return FALSE;
    *rec = *params;
    COPY_ARRAY(pBuffers, n, VkBuffer);
    COPY_ARRAY(pOffsets, n, VkDeviceSize);
    COPY_ARRAY(pSizes, n, VkDeviceSize);
    COPY_ARRAY(pStrides, n, VkDeviceSize);
    return TRUE;
}

BOOL wine_vk_batch_vkCmdBindDescriptorSets(struct vkCmdBindDescriptorSets_params *params)
{
    char *extra;
    struct vkCmdBindDescriptorSets_params *rec = wine_vk_batch_reserve(unix_vkCmdBindDescriptorSets, sizeof(*params),
            ARRAY_BYTES(pDescriptorSets, params->descriptorSetCount, VkDescriptorSet)
            + ARRAY_BYTES(pDynamicOffsets, params->dynamicOffsetCount, uint32_t), &extra);
    if (!rec) return FALSE;
    *rec = *params;
    COPY_ARRAY(pDescriptorSets, params->descriptorSetCount, VkDescriptorSet);
    COPY_ARRAY(pDynamicOffsets, params->dynamicOffsetCount, uint32_t);
    return TRUE;
}

BOOL wine_vk_batch_vkCmdPushConstants(struct vkCmdPushConstants_params *params)
{
    char *extra;
    struct vkCmdPushConstants_params *rec = wine_vk_batch_reserve(unix_vkCmdPushConstants, sizeof(*params),
            ARRAY_BYTES(pValues, params->size, char), &extra);
    if (!rec) return FALSE;
    *rec = *params;
    COPY_ARRAY(pValues, params->size, char);
    return TRUE;
}

BOOL wine_vk_batch_vkCmdSetViewport(unsigned int code, struct vkCmdSetViewport_params *params)
{
    char *extra;
    struct vkCmdSetViewport_params *rec = wine_vk_batch_reserve(code, sizeof(*params),
            ARRAY_BYTES(pViewports, params->viewportCount, VkViewport), &extra);
    if (!rec) return FALSE;
    *rec = *params;
    COPY_ARRAY(pViewports, params->viewportCount, VkViewport);
    return TRUE;
}

BOOL wine_vk_batch_vkCmdSetViewportWithCount(unsigned int code, struct vkCmdSetViewportWithCount_params *params)
{
    char *extra;
    struct vkCmdSetViewportWithCount_params *rec = wine_vk_batch_reserve(code, sizeof(*params),
            ARRAY_BYTES(pViewports, params->viewportCount, VkViewport), &extra);
    if (!rec) return FALSE;
    *rec = *params;
    COPY_ARRAY(pViewports, params->viewportCount, VkViewport);
    return TRUE;
}

BOOL wine_vk_batch_vkCmdSetScissor(unsigned int code, struct vkCmdSetScissor_params *params)
{
    char *extra;
    struct vkCmdSetScissor_params *rec = wine_vk_batch_reserve(code, sizeof(*params),
            ARRAY_BYTES(pScissors, params->scissorCount, VkRect2D), &extra);
    if (!rec) return FALSE;
    *rec = *params;
    COPY_ARRAY(pScissors, params->scissorCount, VkRect2D);
    return TRUE;
}

BOOL wine_vk_batch_vkCmdSetScissorWithCount(unsigned int code, struct vkCmdSetScissorWithCount_params *params)
{
    char *extra;
    struct vkCmdSetScissorWithCount_params *rec = wine_vk_batch_reserve(code, sizeof(*params),
            ARRAY_BYTES(pScissors, params->scissorCount, VkRect2D), &extra);
    if (!rec) return FALSE;
    *rec = *params;
    COPY_ARRAY(pScissors, params->scissorCount, VkRect2D);
    return TRUE;
}

BOOL wine_vk_batch_vkCmdSetBlendConstants(struct vkCmdSetBlendConstants_params *params)
{
    char *extra;
    struct vkCmdSetBlendConstants_params *rec = wine_vk_batch_reserve(unix_vkCmdSetBlendConstants, sizeof(*params),
            ARRAY_BYTES(blendConstants, 4, float), &extra);
    if (!rec) return FALSE;
    *rec = *params;
    COPY_ARRAY(blendConstants, 4, float);
    return TRUE;
}

BOOL wine_vk_batch_vkUpdateDescriptorSetWithTemplate(unsigned int code, struct vkUpdateDescriptorSetWithTemplate_params *params)
{
    uint32_t size;
    char *extra;
    struct vkUpdateDescriptorSetWithTemplate_params *rec;

    if (!batch_enabled || !params->pData) return FALSE;
    if (!(size = template_lookup(params->descriptorUpdateTemplate))) return FALSE;
    if (!(rec = wine_vk_batch_reserve(code, sizeof(*params), (size + 7) & ~7u, &extra))) return FALSE;
    *rec = *params;
    memcpy(extra, params->pData, size);
    rec->pData = extra;
    return TRUE;
}

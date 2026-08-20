from django.db import models

# class Video(models.Model):
#     url = models.URLField()
#     created_at = models.DateTimeField(auto_now_add=True)

# class TranscriptSegment(models.Model):
#     video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name='segments')
#     start = models.FloatField()
#     end = models.FloatField()
#     text = models.TextField()

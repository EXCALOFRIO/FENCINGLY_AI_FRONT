import { useLayoutEffect, useRef } from 'react'
import { useI18n } from '../../lib/i18n'
import { poseAt, poseJointObserved, poseJointPoint, type PoseData } from '../../lib/analysis'
import { positive } from '../review-time'
import './MotionReplay.css'

export function PoseView({ pose, time, fps, pixelSegments }: {
  pose: PoseData
  time: number
  fps: number | null
  pixelSegments?: [[number, number], [number, number]][]
}) {
  const { t } = useI18n()
  const element = useRef<HTMLCanvasElement>(null)
  const frame = poseAt(pose.frames, time, fps)
  const segments = pose.space === 'image_pixels' && frame?.t === time ? pixelSegments : undefined
  const width = 960
  const height = Math.round(width * pose.height / pose.width)
  const available = positive(pose.width) && positive(pose.height) && height > 0 && height <= 3840
  // Clear stale geometry before painting, even when the reference pose did not change.
  useLayoutEffect(() => {
    const ctx = element.current?.getContext('2d')
    if (!ctx || !available) return
    ctx.clearRect(0, 0, width, height)
    if (!frame) return
    const scale = width / pose.width
    for (const side of [0, 1] as const) {
      const joints = side === 0 ? frame.left : frame.right
      const points = joints.map((_, j) => poseJointPoint(pose, frame, side, j))
      ctx.strokeStyle = ctx.fillStyle = side === 0 ? '#67d7ed' : '#c5afff'
      ctx.lineWidth = 4
      ctx.lineCap = 'round'
      for (const [i, j] of pose.links) {
        const a = points[i]
        const b = points[j]
        if (!a || !b) continue
        const measured = poseJointObserved(frame, side, i) && poseJointObserved(frame, side, j)
        ctx.setLineDash(measured ? [] : [5, 8])
        ctx.beginPath()
        ctx.moveTo(a[0] * scale, a[1] * scale)
        ctx.lineTo(b[0] * scale, b[1] * scale)
        ctx.stroke()
      }
      ctx.setLineDash([])
      points.forEach((p, j) => {
        if (!p) return
        ctx.beginPath()
        ctx.arc(p[0] * scale, p[1] * scale, 5, 0, Math.PI * 2)
        if (poseJointObserved(frame, side, j)) ctx.fill()
        else ctx.stroke()
      })
    }
    if (segments?.length && frame.supported.some(Boolean)) {
      // Neutral colour, no inferred owners, joins, guard or tip.
      ctx.strokeStyle = '#ffc857'
      ctx.lineWidth = 3
      ctx.lineCap = 'butt'
      ctx.beginPath()
      for (const [[x1, y1], [x2, y2]] of segments) {
        ctx.moveTo(x1 * scale, y1 * scale)
        ctx.lineTo(x2 * scale, y2 * scale)
      }
      ctx.stroke()
    }
  }, [pose, frame, available, height, segments])
  const gap = !available || !frame || !frame.supported.some(Boolean) || pose.status === 'unavailable'
  return <div className="replay-pose">
    {available && <canvas width={width} height={height} ref={element} aria-label={t('2D pose in the image plane', 'Pose 2D en el plano de la imagen', 'Posa 2D nel piano immagine')} />}
    {gap && <span>{t('No supported pose here', 'Sin pose válida en este instante', 'Nessuna posa valida in questo istante')}</span>}
  </div>
}

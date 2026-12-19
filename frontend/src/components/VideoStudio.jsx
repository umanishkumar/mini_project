
import { useState } from 'react'
import {
  Check,
  Copy,
  Camera,
  Clapperboard,
  Lightbulb,
  Smartphone,
  Film,
  Mic,
  Captions,
  ChevronDown,
  ChevronUp,
  RotateCcw,
  Sparkles,
  Clock,
  ClipboardCheck,
  Sun,
  MapPin,
  Package,
} from 'lucide-react'

function CopyButton({ text, label = 'COPY' }) {
  const [copied, setCopied] = useState(false)

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(text || '')
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      setCopied(false)
    }
  }

  return (
    <button
      type="button"
      onClick={handleCopy}
      className="shoot-copy-button"
    >
      {copied ? <Check size={13} /> : <Copy size={13} />}
      {copied ? 'COPIED' : label}
    </button>
  )
}

function SectionHeading({ icon: Icon, eyebrow, title, description }) {
  return (
    <div className="shoot-section-heading">
      <div className="shoot-section-icon">
        <Icon size={17} />
      </div>

      <div>
        <span>{eyebrow}</span>
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
    </div>
  )
}

function InstructionList({ items = [], icon: Icon = Check }) {
  if (!Array.isArray(items) || !items.length) return null

  return (
    <ul className="shoot-instruction-list">
      {items.map((item, index) => (
        <li key={index}>
          <span className="shoot-instruction-icon">
            <Icon size={13} />
          </span>
          <span>{item}</span>
        </li>
      ))}
    </ul>
  )
}

function StoryboardScene({ scene, index }) {
  const [expanded, setExpanded] = useState(true)

  return (
    <article className="shoot-scene">
      <button
        type="button"
        className="shoot-scene-header"
        onClick={() => setExpanded(value => !value)}
      >
        <div className="shoot-scene-number">
          {String(scene.scene_number || index + 1).padStart(2, '0')}
        </div>

        <div className="shoot-scene-summary">
          <span>SCENE {index + 1}</span>
          <strong>{scene.purpose || `Scene ${index + 1}`}</strong>
        </div>

        <div className="shoot-scene-duration">
          <Clock size={12} />
          {scene.duration || '—'}
        </div>

        {expanded ? <ChevronUp size={17} /> : <ChevronDown size={17} />}
      </button>

      {expanded && (
        <div className="shoot-scene-body">
          {scene.visual && (
            <div className="shoot-scene-visual">
              <span>WHAT TO RECORD</span>
              <p>{scene.visual}</p>
            </div>
          )}

          <div className="shoot-scene-details">
            {scene.camera_angle && (
              <div>
                <span>CAMERA ANGLE</span>
                <p>{scene.camera_angle}</p>
              </div>
            )}

            {scene.framing && (
              <div>
                <span>FRAMING</span>
                <p>{scene.framing}</p>
              </div>
            )}
          </div>

          {scene.action && (
            <div className="shoot-scene-instruction">
              <strong>YOUR ACTION</strong>
              <p>{scene.action}</p>
            </div>
          )}

          {scene.dialogue && (
            <div className="shoot-scene-script">
              <div className="shoot-script-heading">
                <Mic size={13} />
                WHAT TO SAY
                <CopyButton text={scene.dialogue} />
              </div>
              <p>{scene.dialogue}</p>
            </div>
          )}

          {scene.on_screen_text && (
            <div className="shoot-scene-text">
              <div className="shoot-script-heading">
                <Captions size={13} />
                ON-SCREEN TEXT
                <CopyButton text={scene.on_screen_text} />
              </div>
              <p>{scene.on_screen_text}</p>
            </div>
          )}

          {scene.transition && (
            <div className="shoot-scene-transition">
              <span>TRANSITION</span>
              <p>{scene.transition}</p>
            </div>
          )}
        </div>
      )}
    </article>
  )
}

export default function VideoStudio({
  brand,
  idea,
  blueprint,
  onStartOver,
}) {
  const [completed, setCompleted] = useState({})
  const [activeTab, setActiveTab] = useState('storyboard')

  const creative = blueprint?.creative_direction || {}
  const setup = blueprint?.shooting_setup || {}
  const publishing = blueprint?.publishing || {}

  const storyboard = Array.isArray(blueprint?.storyboard)
    ? blueprint.storyboard
    : []

  const editingPlan = Array.isArray(blueprint?.editing_plan)
    ? blueprint.editing_plan
    : []

  const checklist = Array.isArray(blueprint?.final_checklist)
    ? blueprint.final_checklist
    : []

  const hashtags = Array.isArray(publishing.hashtags)
    ? publishing.hashtags
    : []

  const completedCount = Object.values(completed).filter(Boolean).length
  const progress = checklist.length
    ? Math.round((completedCount / checklist.length) * 100)
    : 0

  const title =
    idea?.title ||
    idea?.concept ||
    'Your selected Reel idea'

  function toggleChecklistItem(index) {
    setCompleted(current => ({
      ...current,
      [index]: !current[index],
    }))
  }

  if (!blueprint) {
    return (
      <div className="page-container">
        <section className="shoot-empty">
          <Sparkles size={25} />
          <h2>Your production blueprint is not available.</h2>
          <p>Return to your ideas and select a concept again.</p>
          <button type="button" onClick={onStartOver}>
            <RotateCcw size={14} />
            Return to workspace
          </button>
        </section>
      </div>
    )
  }

  return (
    <div className="page-container pb-16 shoot-studio">

      {/* HERO */}

      <section className="shoot-hero">
        <div className="shoot-hero-copy">
          <div className="shoot-kicker">
            <span className="shoot-kicker-dot" />
            <Camera size={13} />
            SHOOT IT YOURSELF
          </div>

          <h1>
            Make it real.
            <br />
            <span>One shot at a time.</span>
          </h1>

          <p>
            Your idea is now a practical filming plan.
            Use your phone, follow the scenes and create
            the Reel yourself.
          </p>

          <div className="shoot-hero-meta">
            <span><Smartphone size={13} /> Smartphone production</span>
            <span><Film size={13} /> Vertical 9:16</span>
            <span><Clock size={13} /> {creative.target_duration || 'Reel format'}</span>
          </div>
        </div>

        <div className="shoot-hero-mark">
          <div className="shoot-hero-orbit">
            <div className="shoot-hero-orbit-inner">
              <Clapperboard size={31} />
            </div>
          </div>
          <span>YOUR PRODUCTION WORKSPACE</span>
        </div>
      </section>

      {/* SELECTED IDEA */}

      <section className="shoot-selected-idea">
        <div className="shoot-selected-icon">
          <Lightbulb size={19} />
        </div>

        <div>
          <span>SELECTED CONTENT CONCEPT</span>
          <h2>{title}</h2>
          {brand?.name && <p>Created for {brand.name}</p>}
        </div>
      </section>

      {/* CREATIVE DIRECTION */}

      <section className="shoot-card">
        <SectionHeading
          icon={Sparkles}
          eyebrow="01 / CREATIVE DIRECTION"
          title="Understand the Reel before filming"
          description="Know what the video should communicate and how it should feel."
        />

        <div className="shoot-direction-grid">
          <div className="shoot-direction-main">
            <span>THE CREATIVE APPROACH</span>
            <p>{creative.summary || 'Follow the scene-by-scene production plan below.'}</p>
          </div>

          <div className="shoot-direction-item">
            <span>OBJECTIVE</span>
            <p>{creative.objective || 'Communicate the selected content idea clearly.'}</p>
          </div>

          <div className="shoot-direction-item">
            <span>OPENING HOOK</span>
            <p>{creative.hook || 'Start with the most engaging visual from your concept.'}</p>
            {creative.hook && <CopyButton text={creative.hook} />}
          </div>

          <div className="shoot-direction-item">
            <span>VISUAL STYLE</span>
            <p>{creative.visual_style || 'Natural, clear and authentic footage.'}</p>
          </div>
        </div>
      </section>

      {/* TAB NAVIGATION */}

      <div className="shoot-tabs">
        <button
          type="button"
          className={activeTab === 'storyboard' ? 'active' : ''}
          onClick={() => setActiveTab('storyboard')}
        >
          <Film size={15} />
          Storyboard
        </button>

        <button
          type="button"
          className={activeTab === 'setup' ? 'active' : ''}
          onClick={() => setActiveTab('setup')}
        >
          <Camera size={15} />
          Shooting setup
        </button>

        <button
          type="button"
          className={activeTab === 'editing' ? 'active' : ''}
          onClick={() => setActiveTab('editing')}
        >
          <Clapperboard size={15} />
          Editing
        </button>

        <button
          type="button"
          className={activeTab === 'publish' ? 'active' : ''}
          onClick={() => setActiveTab('publish')}
        >
          <Captions size={15} />
          Publish
        </button>
      </div>

      {/* STORYBOARD */}

      {activeTab === 'storyboard' && (
        <section className="shoot-card">
          <SectionHeading
            icon={Film}
            eyebrow="02 / SCENE-BY-SCENE PLAN"
            title="Your shooting storyboard"
            description="Record each scene in order. Follow the visual, camera and action instructions."
          />

          <div className="shoot-storyboard">
            {storyboard.map((scene, index) => (
              <StoryboardScene
                key={`${scene.scene_number || index}`}
                scene={scene}
                index={index}
              />
            ))}
          </div>

          {storyboard.length === 0 && (
            <p>No storyboard scenes were returned.</p>
          )}

          {blueprint.voiceover_script && (
            <div className="shoot-voiceover">
              <div className="shoot-script-heading">
                <Mic size={14} />
                COMPLETE VOICEOVER SCRIPT
                <CopyButton text={blueprint.voiceover_script} />
              </div>
              <p style={{ whiteSpace: 'pre-line', lineHeight: 1.7 }}>{blueprint.voiceover_script}</p>
            </div>
          )}
        </section>
      )}

      {/* SHOOTING SETUP */}

      {activeTab === 'setup' && (
        <section className="shoot-card">
          <SectionHeading
            icon={Camera}
            eyebrow="03 / BEFORE YOU RECORD"
            title="Set up your shoot"
            description="Prepare your phone and surroundings before recording the scenes."
          />

          <div className="shoot-setup-grid">
            <div className="shoot-setup-item">
              <Smartphone size={18} />
              <h3>Phone setup</h3>
              <InstructionList items={setup.phone_setup} />
            </div>

            <div className="shoot-setup-item">
              <Sun size={18} />
              <h3>Lighting</h3>
              <InstructionList items={setup.lighting} />
            </div>

            <div className="shoot-setup-item">
              <MapPin size={18} />
              <h3>Location</h3>
              <InstructionList items={setup.location} />
            </div>

            <div className="shoot-setup-item">
              <Package size={18} />
              <h3>Props and materials</h3>
              <InstructionList items={setup.props} />
            </div>
          </div>

          <div className="shoot-filming-tips">
            <h3>Practical filming tips</h3>
            <InstructionList items={setup.filming_tips} icon={Check} />
          </div>
        </section>
      )}

      {/* EDITING */}

      {activeTab === 'editing' && (
        <section className="shoot-card">
          <SectionHeading
            icon={Clapperboard}
            eyebrow="04 / POST-PRODUCTION"
            title="Edit your recorded footage"
            description="Follow these steps after you finish recording."
          />

          <div className="shoot-editing-list">
            {editingPlan.map((item, index) => (
              <div className="shoot-editing-step" key={index}>
                <div className="shoot-editing-number">
                  {String(item.step || index + 1).padStart(2, '0')}
                </div>
                <div>
                  <h3>{item.instruction}</h3>
                  <p>{item.details}</p>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* PUBLISH */}

      {activeTab === 'publish' && (
        <section className="shoot-card">
          <SectionHeading
            icon={Captions}
            eyebrow="05 / FINAL OUTPUT"
            title="Prepare your Instagram Reel"
            description="Use the suggested caption and publishing notes when your edit is complete."
          />

          {publishing.cover_text && (
            <div className="shoot-publish-block">
              <div className="shoot-script-heading">
                COVER TEXT
                <CopyButton text={publishing.cover_text} />
              </div>
              <p>{publishing.cover_text}</p>
            </div>
          )}

          {publishing.caption && (
            <div className="shoot-publish-block">
              <div className="shoot-script-heading">
                CAPTION
                <CopyButton text={publishing.caption} />
              </div>
              <p>{publishing.caption}</p>
            </div>
          )}

          {hashtags.length > 0 && (
            <div className="shoot-publish-block">
              <div className="shoot-script-heading">
                HASHTAGS
                <CopyButton text={hashtags.join(' ')} label="COPY ALL" />
              </div>
              <div className="shoot-hashtags">
                {hashtags.map((tag, index) => (
                  <span key={`${tag}-${index}`}>{tag}</span>
                ))}
              </div>
            </div>
          )}

          <div className="shoot-filming-tips">
            <h3>Publishing tips</h3>
            <InstructionList items={publishing.publishing_tips} />
          </div>
        </section>
      )}

      {/* PRODUCTION CHECKLIST */}

      <section className="shoot-card shoot-checklist-card">
        <SectionHeading
          icon={ClipboardCheck}
          eyebrow="06 / PRODUCTION TRACKER"
          title="Your production checklist"
          description="Tick each task as you complete it. Your progress is tracked while this studio is open."
        />

        <div className="shoot-checklist-progress">
          <div>
            <strong>{completedCount} of {checklist.length}</strong>
            <span>tasks completed</span>
          </div>
          <strong>{progress}%</strong>
        </div>

        <div className="shoot-progress-track">
          <div style={{ width: `${progress}%` }} />
        </div>

        <div className="shoot-checklist">
          {checklist.map((item, index) => (
            <label
              className={`shoot-checklist-item ${completed[index] ? 'completed' : ''}`}
              key={index}
            >
              <input
                type="checkbox"
                checked={Boolean(completed[index])}
                onChange={() => toggleChecklistItem(index)}
              />
              <span className="shoot-custom-check">
                {completed[index] && <Check size={12} />}
              </span>
              <span>{item}</span>
            </label>
          ))}
        </div>
      </section>

      {/* FOOTER */}

      <div className="shoot-footer">
        <div>
          <span className="shoot-footer-mark">
            <Check size={14} />
          </span>
          <span>Your Reel. Your footage. Your creative control.</span>
        </div>

        <button
          type="button"
          onClick={onStartOver}
          className="shoot-start-over"
        >
          <RotateCcw size={14} />
          CREATE ANOTHER REEL
        </button>
      </div>

    </div>
  )
}

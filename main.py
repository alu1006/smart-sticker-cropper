import sys
import os
import uuid
from PyQt6.QtWidgets import (QApplication, QMainWindow, QGraphicsView, QGraphicsScene, 
                             QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsPathItem, QFileDialog, 
                             QDockWidget, QVBoxLayout, QHBoxLayout, QWidget, QPushButton, QCheckBox, 
                             QRadioButton, QButtonGroup, QLabel, QListWidget, QListWidgetItem, 
                             QToolBar, QMessageBox, QSplitter, QMenu, QAbstractItemView, QStackedWidget, QScrollArea, QSlider, QColorDialog, QComboBox, QGraphicsItem, QStatusBar, QGraphicsLineItem)
from PyQt6.QtCore import Qt, QRectF, QPointF, pyqtSignal, QObject, QSize, QRunnable, QThreadPool, pyqtSlot, QTimer, QPropertyAnimation, QEasingCurve, QAbstractAnimation
from PyQt6.QtGui import QPixmap, QImage, QPen, QColor, QAction, QIcon, QPainterPath, QKeySequence, QActionGroup, QPainter, QBrush, QCursor, QUndoStack, QUndoCommand, QLinearGradient
from PIL import Image, ImageQt, ImageDraw
from image_processor import ImageProcessor
import numpy as np
import time

# --- Undo Commands ---
class AddItemCommand(QUndoCommand):
    def __init__(self, scene, item, item_map, preview_list, main_window):
        super().__init__("Add Item")
        self.scene = scene
        self.item = item
        self.item_map = item_map
        self.preview_list = preview_list
        self.main_window = main_window
        self.first_execution = True

    def redo(self):
        # On first execution, the item is already added by the mouse event logic?
        # Actually, standard pattern: logic creates command, pushes to stack. Stack calls redo().
        # So logic should NOT add item directly, but push command.
        
        if not self.first_execution:
             self.scene.addItem(self.item)
             self.main_window.on_item_added(self.item)
        self.first_execution = False

    def undo(self):
        # Remove from scene and list
        # Logic similar to delete
        self.scene.removeItem(self.item)
        list_item = self.item_map.get(self.item)
        if list_item:
             row = self.preview_list.row(list_item)
             self.preview_list.takeItem(row)
             del self.item_map[self.item]

class RemoveItemCommand(QUndoCommand):
    def __init__(self, scene, item, item_map, preview_list):
        super().__init__("Delete Item")
        self.scene = scene
        self.item = item
        self.item_map = item_map
        self.preview_list = preview_list
        # Store data needed to restore list item?
        # Listing item creation is complex (icon generation).
        # We can just hide/show the list item if we keep it? 
        # Or better: We store the list_item object and re-insert it.
        self.list_item = item_map.get(item)
        self.list_row = preview_list.row(self.list_item) if self.list_item else -1

    def redo(self):
        if self.list_item:
             self.preview_list.takeItem(self.preview_list.row(self.list_item))
             if self.item in self.item_map:
                 del self.item_map[self.item]
        self.scene.removeItem(self.item)

    def undo(self):
        self.scene.addItem(self.item)
        if self.list_item and self.list_row >= 0:
             self.preview_list.insertItem(self.list_row, self.list_item)
             self.item_map[self.item] = self.list_item

class GeometryChangeCommand(QUndoCommand):
    def __init__(self, item, old_rect, new_rect):
        super().__init__("Resize Item")
        self.item = item
        self.old_rect = old_rect
        self.new_rect = new_rect

    def redo(self):
        self.item.setRect(self.new_rect)
        self.item.update_handle_positions() # Helper we need to add/expose
        self.item.signals.itemChanged.emit(self.item)

    def undo(self):
        self.item.setRect(self.old_rect)
        self.item.update_handle_positions()
        self.item.signals.itemChanged.emit(self.item)

class PropertyChangeCommand(QUndoCommand):
    def __init__(self, list_item, setting_key, old_value, new_value, main_window):
        super().__init__(f"Change {setting_key}")
        self.list_item = list_item
        self.key = setting_key
        self.old_value = old_value
        self.new_value = new_value
        self.main_window = main_window

    def redo(self):
        self._update_setting(self.new_value)

    def undo(self):
        self._update_setting(self.old_value)
        
    def _update_setting(self, value):
        settings = self.list_item.data(Qt.ItemDataRole.UserRole + 1) or {}
        settings[self.key] = value
        self.list_item.setData(Qt.ItemDataRole.UserRole + 1, settings)
        
        # Trigger update
        graphics_item = self.list_item.data(Qt.ItemDataRole.UserRole)
        if graphics_item:
            # Force update thumbnail/canvas
            self.main_window.update_thumbnail(graphics_item, is_new=False)

# --- Custom Signals ---
class SceneSignals(QObject):
    itemAdded = pyqtSignal(object)
    itemChanged = pyqtSignal(object)

# --- Threading Support ---
class WorkerSignals(QObject):
    finished = pyqtSignal(object) # Result
    error = pyqtSignal(str)

class Worker(QRunnable):
    def __init__(self, fn, *args, **kwargs):
        super(Worker, self).__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    @pyqtSlot()
    def run(self):
        try:
            result = self.fn(*self.args, **self.kwargs)
            self.signals.finished.emit(result)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.signals.error.emit(str(e))

class ScannerItem(QGraphicsRectItem):
    def __init__(self, parent_rect, parent=None):
        # Initial rect is just a thin line
        super().__init__(0, 0, parent_rect.width(), 4, parent)
        self.parent_h = parent_rect.height()
        self.parent_w = parent_rect.width()
        self.x_off = parent_rect.x()
        self.y_off = parent_rect.y()
        self.setPos(self.x_off, self.y_off)
        
        # Style: Cyan Glowing Line
        gradient = QLinearGradient(0, 0, self.parent_w, 0)
        gradient.setColorAt(0, QColor(0, 255, 255, 0))
        gradient.setColorAt(0.5, QColor(0, 255, 255, 200))
        gradient.setColorAt(1, QColor(0, 255, 255, 0))
        
        self.setBrush(QBrush(gradient))
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setZValue(10) # On top
        
        # Animation
        self.y_pos = 0
        self.direction = 1
        self.timer = QTimer()
        self.timer.timeout.connect(self.animate_step)
        
    def animate_step(self):
        step = 5
        self.y_pos += step * self.direction
        
        if self.y_pos > self.parent_h:
            self.y_pos = 0 # Loop
            
        self.setPos(self.x_off, self.y_off + self.y_pos)

    def start(self):
        self.show()
        if not self.timer.isActive():
            self.timer.start(16) # ~60 FPS

    def stop(self):
        self.timer.stop()
        self.hide()

    def update_geometry(self, rect):
        self.parent_w = rect.width()
        self.parent_h = rect.height()
        self.x_off = rect.x()
        self.y_off = rect.y()
        
        self.setRect(0, 0, self.parent_w, 4)
        
        gradient = QLinearGradient(0, 0, self.parent_w, 0)
        gradient.setColorAt(0, QColor(0, 255, 255, 0))
        gradient.setColorAt(0.5, QColor(0, 255, 255, 200))
        gradient.setColorAt(1, QColor(0, 255, 255, 0))
        self.setBrush(QBrush(gradient))
        
        # Update pos immediately
        self.setPos(self.x_off, self.y_off + self.y_pos)

# --- Graphics Items ---

class HandleItem(QGraphicsRectItem):
    def __init__(self, position_flags, parent):
        super().__init__(-4, -4, 8, 8, parent)
        self.position_flags = position_flags
        self.setBrush(QBrush(QColor("blue")))
        self.setPen(QPen(QColor("black"), 1))
        # Important: Don't let handle move independently visually, we want to control it via logic?
        # Actually, ItemIsMovable lets it be dragged. We intercept the movement.
        self.setFlags(QGraphicsRectItem.GraphicsItemFlag.ItemIsMovable |
                      QGraphicsRectItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)

    def hoverEnterEvent(self, event):
        self.setBrush(QBrush(QColor("red")))
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.setBrush(QBrush(QColor("blue")))
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event):
        self._start_pos = event.scenePos()
        if self.parentItem():
            self.parentItem().prepare_resize()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self.parentItem():
            self.parentItem().finish_resize()
        super().mouseReleaseEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            # Notify parent to resize
            # value is the new pos
            if self.parentItem():
                self.parentItem().handle_moved(self, value)
                # We return the value properly?
                # Actually if parent logic resizes parent rect, it will trigger _update_handle_positions
                # which sets handle position. 
                # So we might fight.
                # Better approach: 
                # Let handle move, calculate new rect, set new rect, and force handle positions to match new rect corners.
                pass
        return super().itemChange(change, value)

class ResizableRectItem(QGraphicsRectItem):
    def __init__(self, rect, parent=None):
        super().__init__(rect, parent)
        self.setFlags(QGraphicsRectItem.GraphicsItemFlag.ItemIsMovable | 
                      QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable |
                      QGraphicsRectItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setPen(QPen(QColor(255, 0, 0), 2))
        self.setBrush(QColor(255, 0, 0, 50))
        self.signals = SceneSignals()
        self.handles = {}
        
        # Scanner Effect
        self.scanner_item = ScannerItem(rect, self)
        self.scanner_item.hide()
        
        # Checkerboard Background (To hide original image and show transparency)
        self.bg_item = QGraphicsRectItem(self)
        self.bg_item.setPen(QPen(Qt.PenStyle.NoPen))
        # Create checkerboard brush
        pix_check = QPixmap(20, 20)
        pix_check.fill(QColor(240, 240, 240))
        painter = QPainter(pix_check)
        painter.fillRect(0, 0, 10, 10, QColor(200, 200, 200))
        painter.fillRect(10, 10, 10, 10, QColor(200, 200, 200))
        painter.end()
        self.bg_item.setBrush(QBrush(pix_check))
        self.bg_item.setZValue(-2) 
        self.bg_item.hide()
        
        # Preview Item (Holds the processed image)
        self.preview_item = QGraphicsPixmapItem(self)
        self.preview_item.setZValue(-1) # Draw behind the border/handles but above the scene background
        self.preview_item.hide()
        
        self._create_handles()
        self._updating_handles = False
        self._start_rect = None
        
        self.update_handle_positions()

    def start_scanning(self):
        self.scanner_item.update_geometry(self.rect())
        self.scanner_item.start()
        
    def stop_scanning(self):
        self.scanner_item.stop()

    def set_preview_image(self, pixmap):
        r = self.rect()
        
        if not pixmap or pixmap.isNull():
            self.preview_item.hide()
            self.bg_item.hide()
            return

        self.preview_item.setPixmap(pixmap)
        self.preview_item.setPos(r.x(), r.y())
        self.preview_item.show()
        
        self.bg_item.setRect(r)
        self.bg_item.show()
        
        # Ensure scanner is on top if active (though ZValue 10 should handle it)


    def prepare_resize(self):
        self._start_rect = self.rect()

    def finish_resize(self):
        new_rect = self.rect()
        if self._start_rect and self._start_rect != new_rect:
             # Push Command
             scene = self.scene()
             if hasattr(scene, "undo_stack") and scene.undo_stack:
                 cmd = GeometryChangeCommand(self, self._start_rect, new_rect)
                 scene.undo_stack.push(cmd)
        self._start_rect = None

    def _create_handles(self):
        # 8 handles: TopLeft, TopMiddle, TopRight, MiddleRight, BottomRight, BottomMiddle, BottomLeft, MiddleLeft
        # Flags: (Top, Bottom, Left, Right)
        flags = {
            "tl": (1, 0, 1, 0), "tm": (1, 0, 0, 0), "tr": (1, 0, 0, 1),
            "mr": (0, 0, 0, 1),
            "br": (0, 1, 0, 1), "bm": (0, 1, 0, 0), "bl": (0, 1, 1, 0),
            "ml": (0, 0, 1, 0)
        }
        
        for name, flag in flags.items():
            handle = HandleItem(flag, self)
            self.handles[name] = handle
            
        self.handles[name] = handle
            
        self.update_handle_positions()

    def update_handle_positions(self):
        self._updating_handles = True
        r = self.rect()
        
        self.handles["tl"].setPos(r.left(), r.top())
        self.handles["tm"].setPos(r.center().x(), r.top())
        self.handles["tr"].setPos(r.right(), r.top())
        self.handles["mr"].setPos(r.right(), r.center().y())
        self.handles["br"].setPos(r.right(), r.bottom())
        self.handles["bm"].setPos(r.center().x(), r.bottom())
        self.handles["bl"].setPos(r.left(), r.bottom())
        self.handles["ml"].setPos(r.left(), r.center().y())
        self._updating_handles = False

    def itemChange(self, change, value):
        if change == QGraphicsRectItem.GraphicsItemChange.ItemPositionHasChanged:
             # Just moved
             pass
        if change == QGraphicsRectItem.GraphicsItemChange.ItemSelectedHasChanged:
            # Show/Hide handles based on selection
            for handle in self.handles.values():
                handle.setVisible(value)
                
        return super().itemChange(change, value)
        
    def mousePressEvent(self, event):
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        # If dragging a handle, the handle itself moves. 
        # But wait, handles are children. If we drag a handle, we want to resize THIS rect.
        # HandleItem is Movable, so it gets mouse events.
        super().mouseMoveEvent(event)
    
    # We need to listen to handle movements
    # Since handles are children, their position is relative to parent (this rect).
    # This is tricky because QGraphicsRectItem defines the visual rect via .rect(), not children.
    # A common pattern: Parent handles the logic.
    # Let's override child's ItemPositionChange? Or have handle call parent?
    
    def handle_moved(self, handle, new_pos):
        if self._updating_handles:
            return

        r = self.rect()
        top, bottom, left, right = handle.position_flags
        
        x, y, w, h = r.x(), r.y(), r.width(), r.height()
        
        # New position in local coords
        nx, ny = new_pos.x(), new_pos.y()
        
        # Adjust rect based on handle flags
        if top:
            h += y - ny
            y = ny
        if bottom:
            h = ny - y
        if left:
            w += x - nx
            x = nx
        if right:
            w = nx - x
            
        # Normalize
        new_rect = QRectF(x, y, w, h).normalized()
        
        # Minimum size constraint
        if new_rect.width() < 10 or new_rect.height() < 10:
            return

        self.setRect(new_rect)
        self.update_handle_positions()
        
        # Update scanner dim too
        self.scanner_item.update_geometry(new_rect)
        
        # Signal change
        # self.signals.itemChanged.emit(self) # Don't emit on drag, wait for release

class PolygonPathItem(QGraphicsPathItem):
    def __init__(self, path, parent=None):
        super().__init__(path, parent)
        self.setFlags(QGraphicsPathItem.GraphicsItemFlag.ItemIsMovable | 
                      QGraphicsPathItem.GraphicsItemFlag.ItemIsSelectable |
                      QGraphicsPathItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setPen(QPen(QColor(0, 0, 255), 2))
        self.setBrush(QColor(0, 0, 255, 50))
        self.original_points = []
        self.signals = SceneSignals()

class GraphicsScene(QGraphicsScene):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.start_point = None
        self.current_item = None
        self.drawing = False
        self.tool_mode = "rect" # "rect" or "lasso"
        self.current_path = None
        self.path_points = []
        self.signals = SceneSignals()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            item = self.itemAt(event.scenePos(), self.views()[0].transform())
            if isinstance(item, (ResizableRectItem, PolygonPathItem, HandleItem)):
                super().mousePressEvent(event)
                return

            self.start_point = event.scenePos()
            self.drawing = True
            
            if self.tool_mode == "rect":
                self.current_item = ResizableRectItem(QRectF(self.start_point, self.start_point))
                self.addItem(self.current_item)
            elif self.tool_mode == "lasso":
                self.path_points = [self.start_point]
                self.current_path = QPainterPath(self.start_point)
                self.current_item = PolygonPathItem(self.current_path)
                self.addItem(self.current_item)
                
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.drawing and self.current_item:
            current_point = event.scenePos()
            
            if self.tool_mode == "rect":
                rect = QRectF(self.start_point, current_point).normalized()
                self.current_item.setRect(rect)
            elif self.tool_mode == "lasso":
                self.path_points.append(current_point)
                self.current_path.lineTo(current_point)
                self.current_item.setPath(self.current_path)
                
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.drawing:
                self.drawing = False
                
                if self.tool_mode == "lasso" and self.current_item:
                    self.current_path.closeSubpath()
                    self.current_item.setPath(self.current_path)
                    self.current_item.original_points = [(p.x(), p.y()) for p in self.path_points]
                
                # Signal new item
                if self.current_item:
                    self.signals.itemAdded.emit(self.current_item)
                
                self.current_item = None
            else:
                # Might have moved an item
                selected_items = self.selectedItems()
                if selected_items:
                    for item in selected_items:
                        if isinstance(item, (ResizableRectItem, PolygonPathItem)):
                             self.signals.itemChanged.emit(item)
                             
        if event.button() == Qt.MouseButton.LeftButton:
            if self.drawing:
                self.drawing = False
                
                if self.tool_mode == "lasso" and self.current_item:
                    self.current_path.closeSubpath()
                    self.current_item.setPath(self.current_path)
                    self.current_item.original_points = [(p.x(), p.y()) for p in self.path_points]
                
                # Signal new item
                if self.current_item:
                    self.signals.itemAdded.emit(self.current_item)
                
                self.current_item = None
            else:
                # Might have moved an item
                selected_items = self.selectedItems()
                if selected_items:
                    for item in selected_items:
                        if isinstance(item, (ResizableRectItem, PolygonPathItem)):
                             self.signals.itemChanged.emit(item)
                             
                             
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Delete or event.key() == Qt.Key.Key_Backspace:
            # Delete selected items
            # We need to signal main window to remove from list logic too?
            # Or main window listening to scene?
            # Scene doesn't easily access MainWindow's list logic directly unless connected.
            # Best way: Emit a signal "itemsDeleted"
            # Or let Main Window handle key press via shortcut.
            # But standard is Scene handles it.
            # Let's emit signal in SceneSignals.
            pass
            
        super().keyPressEvent(event)


class DrawingLabel(QLabel):
    maskChanged = pyqtSignal(object) # Emits PIL Image
    colorPicked = pyqtSignal(object) # Emits (r,g,b) tuple

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = "none" # "restore", "erase", "pick"
        self.brush_size = 20
        self.pil_mask = None # PIL Image (RGB)
        self.original_pixmap = None
        self.processed_pixmap = None
        self.drawing = False
        self.last_point = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMouseTracking(True) # For cursor update

    def get_offset(self):
        if not self.pixmap(): return QPointF(0, 0)
        pw = self.pixmap().width()
        ph = self.pixmap().height()
        w = self.width()
        h = self.height()
        x_off = (w - pw) / 2
        y_off = (h - ph) / 2
        return QPointF(max(0, x_off), max(0, y_off))

    def set_content(self, processed_pmap, original_pmap, mask_img=None):
        self.processed_pixmap = processed_pmap
        self.original_pixmap = original_pmap
        
        w = processed_pmap.width()
        h = processed_pmap.height()
        
        if mask_img:
            # Ensure it is PIL RGB
            if isinstance(mask_img, QImage):
                # Should not happen with new logic but safety
                self.pil_mask = ImageQt.fromqimage(mask_img).convert("RGB")
            else:
                 self.pil_mask = mask_img.convert("RGB")
        else:
            self.pil_mask = Image.new("RGB", (w, h), (0, 0, 0))
            
        # Display initial
        self.setPixmap(self.processed_pixmap)

    def mousePressEvent(self, event):
        if self.mode == "none" or not self.original_pixmap:
            return
            
        if self.mode == "pick":
            if event.button() == Qt.MouseButton.LeftButton:
                offset = self.get_offset()
                pos = event.position() - offset
                x = int(pos.x())
                y = int(pos.y())
                
                # Check bounds
                if 0 <= x < self.original_pixmap.width() and 0 <= y < self.original_pixmap.height():
                    img = self.original_pixmap.toImage()
                    c = img.pixelColor(x, y)
                    self.colorPicked.emit((c.red(), c.green(), c.blue()))
            return

        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = True
            offset = self.get_offset()
            pos = event.position() - offset
            self.last_point = pos
            self.paint_stroke(pos)

    def mouseMoveEvent(self, event):
        # Update Cursor
        offset = self.get_offset()
        pos = event.position() - offset
        x = int(pos.x())
        y = int(pos.y())
        
        in_bounds = False
        if self.original_pixmap:
             if 0 <= x < self.original_pixmap.width() and 0 <= y < self.original_pixmap.height():
                 in_bounds = True
        
        if self.mode == "pick":
            if in_bounds:
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return

        if self.mode in ["restore", "erase"]:
            if in_bounds:
                # TODO: Custom cursor circle? For now Crosshair is fine or just Arrow
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)

        if self.drawing:
            self.paint_stroke(pos)
            self.last_point = pos

    def mouseReleaseEvent(self, event):
        if self.drawing:
            self.drawing = False
            self.last_point = None
            # Emit change
            self.maskChanged.emit(self.pil_mask)

    def paint_stroke(self, current_point):
        if not self.pil_mask: return
        
        # We draw onto PIL Mask
        draw = ImageDraw.Draw(self.pil_mask)
        
        # Coordinates
        # If last_point is None, draw point. Else line.
        
        color = (0, 0, 0) # Erase (default cleanup)
        if self.mode == "restore":
            color = (255, 0, 0) # R channel = Restore
        elif self.mode == "erase":
            color = (0, 0, 255) # B channel = Erase
            
        # Draw on PIL
        width = self.brush_size
        
        start = (self.last_point.x(), self.last_point.y()) if self.last_point else (current_point.x(), current_point.y())
        end = (current_point.x(), current_point.y())
        
        draw.line([start, end], fill=color, width=width)
        # Draw circles at ends for rounded cap
        draw.ellipse((start[0]-width/2, start[1]-width/2, start[0]+width/2, start[1]+width/2), fill=color)
        draw.ellipse((end[0]-width/2, end[1]-width/2, end[0]+width/2, end[1]+width/2), fill=color)
        
        # Update Visual Feedback (Overlay)
        # We need to construct a QPixmap that combines Processed + Mask Overlay
        # This is expensive to do Real-time?
        # Better: Draw on a transparent QPixmap overlay and show it?
        # For simplicity, let's just update the label's pixmap by recommending a refresh?
        # No, that's too slow.
        # We should draw on the current Pixmap temporarily?
        # Or better: Just draw a colored line on the widget itself?
        
        self.update_visual_overlay(start, end, width)


    def update_visual_overlay(self, start, end, width):
        # Draw directly on the currently shown pixmap
        # This is "destructive" to the view but fine since we refresh on release
        
        current_pixmap = self.pixmap()
        painter_visual = QPainter(current_pixmap)
        painter_visual.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        if self.mode == "erase":
            # Erase: Red Overlay (Visual Feedback to show what is being removed - Wait, Erase means transparent)
            # Actually, standard is: Erase = Eraser. Restore = Paint.
            # Visual feedback:
            # Erase -> Paint transparent OR Paint Red to indicate removal?
            # If we paint transparent, user sees checkerboard. That is good.
            painter_visual.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            pen_visual = QPen(Qt.GlobalColor.transparent, self.brush_size, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter_visual.setPen(pen_visual)
            
            p1 = QPointF(start[0], start[1])
            p2 = QPointF(end[0], end[1])
            painter_visual.drawLine(p1, p2)
                
        elif self.mode == "restore":
            # Restore -> Paint Green (Semi-transparent) to show "Adding back"
            # It's better than trying to align a brush pattern which fails.
            # On release, the real image appears.
            painter_visual.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            color = QColor(0, 255, 0, 100) # Semi-transparent Green
            pen_visual = QPen(color, self.brush_size, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter_visual.setPen(pen_visual)
            
            p1 = QPointF(start[0], start[1])
            p2 = QPointF(end[0], end[1])
            painter_visual.drawLine(p1, p2)

        painter_visual.end()
        self.setPixmap(current_pixmap)
        self.repaint()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Magic Sticker Cropper")
        self.resize(1200, 900)

        self.processor = ImageProcessor()
        self.threadpool = QThreadPool()
        
        # Central Widget is a Splitter
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.setCentralWidget(self.splitter)
        
        # Top Area: Stacked Widget (Canvas / Detail Editor)
        self.stack = QStackedWidget()
        self.splitter.addWidget(self.stack)
        
        # Page 0: Graphics View (Canvas)
        self.scene = GraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.stack.addWidget(self.view)
        
        # Page 1: Detail Editor
        self._create_detail_editor()
        
        # Bottom: Preview List
        self.preview_list = QListWidget()
        self.preview_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.preview_list.setIconSize(QSize(150, 150))
        self.preview_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.preview_list.setSpacing(10)
        self.preview_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.splitter.addWidget(self.preview_list)
        
        # Splitter Ratios
        # Splitter Ratios: Top (4) : Bottom (1)
        self.splitter.setStretchFactor(0, 4) 
        self.splitter.setStretchFactor(1, 1)
        
        self.image_item = None
        
        # Mapping: QGraphicsItem -> QListWidgetItem
        self.item_map = {} 
        
        # Undo Stack
        self.undo_stack = QUndoStack(self)
        self.scene.undo_stack = self.undo_stack # Pass to scene
        self.scene.main_window = self # Pass main window for AddItem callback
        
        self._create_dock()
        self._create_toolbar()
        
        # Connections
        self.scene.signals.itemAdded.connect(self.on_item_added)
        self.scene.signals.itemChanged.connect(self.on_item_changed)
        self.scene.selectionChanged.connect(self.on_scene_selection_changed) # Sync selection
        self.preview_list.itemClicked.connect(self.on_list_item_clicked)
        self.preview_list.itemDoubleClicked.connect(self.open_detail_editor)
        self.preview_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.preview_list.customContextMenuRequested.connect(self.show_context_menu)
        
        # Undo Shortcut
        undo_action = QAction(self)
        undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        undo_action.triggered.connect(self.undo_last_action)
        self.addAction(undo_action)
        
        # Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    def on_scene_selection_changed(self):
        # Sync Scene Selection -> List Selection
        # Block signals to prevent recursion if list click triggers scene select
        self.preview_list.blockSignals(True)
        self.preview_list.clearSelection()
        
        selected_items = self.scene.selectedItems()
        for item in selected_items:
            if isinstance(item, (ResizableRectItem, PolygonPathItem)):
                list_item = self.item_map.get(item)
                if list_item:
                    list_item.setSelected(True)
                    # Scroll to ensure visible
                    self.preview_list.scrollToItem(list_item)
        
        self.preview_list.blockSignals(False)

    def _create_dock(self):
        dock = QDockWidget("Settings", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)
        
        widget = QWidget()
        layout = QVBoxLayout()
        
        # --- Stage 3: Background Removal ---
        layout.addWidget(QLabel("<b>Workflow Stage 3: Processing</b>"))
        
        btn_bg_on = QPushButton("Magic BG Removal: ON")
        btn_bg_on.clicked.connect(lambda: self.set_ai_for_selected(True))
        layout.addWidget(btn_bg_on)

        btn_bg_off = QPushButton("Magic BG Removal: OFF")
        btn_bg_off.clicked.connect(lambda: self.set_ai_for_selected(False))
        layout.addWidget(btn_bg_off)
        
        btn_bg_all = QPushButton("Process All Images (Auto BG)")
        btn_bg_all.setToolTip("Turn on Magic BG Removal for ALL items")
        btn_bg_all.clicked.connect(lambda: self.set_ai_for_all(True))
        btn_bg_all.setStyleSheet("background-color: #2196F3; color: white;")
        layout.addWidget(btn_bg_all)

        layout.addSpacing(10)
        
        # Model Selection
        layout.addWidget(QLabel("AI Model (Quality):"))
        self.combo_model = QComboBox()
        self.combo_model.addItems([
            "Standard (u2net)",
            "General Use (isnet-general-use)", 
            "Anime (isnet-anime)"
        ])
        self.combo_model.setToolTip("Select AI Model")
        # Set default to isnet-anime (Index 2)
        self.combo_model.setCurrentIndex(2) 
        self.combo_model.currentTextChanged.connect(self.on_model_combo_changed)
        # User request: "Just keep one". Hiding complexity.
        self.combo_model.setVisible(False) 
        layout.addWidget(self.combo_model)
        
        layout.addSpacing(20)
        
        # --- Stage 4: Export ---
        layout.addWidget(QLabel("<b>Workflow Stage 4: Export</b>"))
        
        # Sticker Type
        layout.addWidget(QLabel("Target Size:"))
        self.size_group = QButtonGroup(self)
        
        self.rb_custom = QRadioButton("Custom Size")
        self.rb_main = QRadioButton("Main (240x240)")
        self.rb_tab = QRadioButton("Tab (96x74)")
        self.rb_sticker = QRadioButton("Sticker (Max 370x320)")
        self.rb_anim = QRadioButton("Animated (Max 320x270)")
        
        self.size_group.addButton(self.rb_custom)
        self.size_group.addButton(self.rb_main)
        self.size_group.addButton(self.rb_tab)
        self.size_group.addButton(self.rb_sticker)
        self.size_group.addButton(self.rb_anim)
        
        self.rb_sticker.setChecked(True)
        
        layout.addWidget(self.rb_custom)
        layout.addWidget(self.rb_main)
        layout.addWidget(self.rb_tab)
        layout.addWidget(self.rb_sticker)
        layout.addWidget(self.rb_anim)
        
        layout.addSpacing(10)
        
        self.cb_trim = QCheckBox("Auto-trim Transparent Edges")
        self.cb_trim.setChecked(True)
        layout.addWidget(self.cb_trim)
        
        layout.addSpacing(20)
        
        btn_export = QPushButton("Export All Previews")
        btn_export.clicked.connect(self.export_images)
        btn_export.setStyleSheet("background-color: #4CAF50; color: white; padding: 10px;")
        layout.addWidget(btn_export)
        
        layout.addStretch()
        
        widget.setLayout(layout)
        dock.setWidget(widget)
        widget.setLayout(layout)
        dock.setWidget(widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _create_detail_editor(self):
        self.detail_widget = QWidget()
        layout = QVBoxLayout()
        
        # Top Bar
        top_bar = QWidget()
        tb_layout = QHBoxLayout() # Need to import QHBoxLayout
        
        btn_back = QPushButton("← Back to Overview")
        btn_back.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        tb_layout.addWidget(btn_back)
        
        tb_layout.addStretch()
        
        self.btn_detail_ai = QPushButton("Magic BG Removal: OFF")
        self.btn_detail_ai.setCheckable(True)
        self.btn_detail_ai.clicked.connect(self.toggle_detail_ai)
        tb_layout.addWidget(self.btn_detail_ai)
        
        top_bar.setLayout(tb_layout)
        layout.addWidget(top_bar)
        
        # Image Area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Image Area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.lbl_detail_image = DrawingLabel()
        self.lbl_detail_image.maskChanged.connect(self.on_manual_mask_changed)
        self.lbl_detail_image.colorPicked.connect(self.on_color_picked)
        scroll.setWidget(self.lbl_detail_image)
        layout.addWidget(scroll)
        
        # Controls Area
        controls_layout = QHBoxLayout()
        
        # Manual Tools
        controls_layout.addWidget(QLabel("Manual:"))
        self.btn_restore = QPushButton("+")
        self.btn_restore.setCheckable(True)
        self.btn_restore.setFixedSize(30, 30)
        self.btn_restore.setToolTip("Restore (Keep Original)")
        self.btn_restore.clicked.connect(lambda: self.set_manual_tool("restore"))
        controls_layout.addWidget(self.btn_restore)
        
        self.btn_erase = QPushButton("-")
        self.btn_erase.setCheckable(True)
        self.btn_erase.setFixedSize(30, 30)
        self.btn_erase.setToolTip("Erase (Remove)")
        self.btn_erase.clicked.connect(lambda: self.set_manual_tool("erase"))
        controls_layout.addWidget(self.btn_erase)
        
        self.slider_brush = QSlider(Qt.Orientation.Horizontal)
        self.slider_brush.setRange(1, 50)
        self.slider_brush.setValue(20)
        self.slider_brush.setFixedWidth(80)
        self.slider_brush.valueChanged.connect(self.on_brush_size_changed)
        controls_layout.addWidget(self.slider_brush)
        
        self.lbl_brush_val = QLabel("20px")
        controls_layout.addWidget(self.lbl_brush_val)
        
        controls_layout.addSpacing(20)
        
        # Detail Settings (Erosion, Alpha Matting, Color Key)
        # Group these into a separate vertical layout for better organization
        detail_settings_layout = QVBoxLayout()
        
        # Erosion
        layout_erosion = QHBoxLayout()
        layout_erosion.addWidget(QLabel("Edge Erosion:"))
        self.slider_erosion = QSlider(Qt.Orientation.Horizontal)
        self.slider_erosion.setRange(0, 10)
        self.slider_erosion.setValue(0) # Set initial value
        self.slider_erosion.setTickInterval(1)
        self.slider_erosion.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider_erosion.setFixedWidth(100) # Keep original width
        self.slider_erosion.valueChanged.connect(self.on_detail_settings_changed)
        layout_erosion.addWidget(self.slider_erosion)
        self.lbl_erosion_val = QLabel("0")
        layout_erosion.addWidget(self.lbl_erosion_val)
        detail_settings_layout.addLayout(layout_erosion)
        
        # Alpha Matting (High Quality)
        self.cb_alpha_matting = QCheckBox("High Quality Edges (Alpha Matting)")
        self.cb_alpha_matting.setToolTip("Slower but better edges")
        self.cb_alpha_matting.stateChanged.connect(self.on_detail_settings_changed)
        detail_settings_layout.addWidget(self.cb_alpha_matting)

        # Color Key
        color_key_layout = QHBoxLayout()
        btn_pick_color = QPushButton("Pick Color Key")
        btn_pick_color.clicked.connect(self.pick_color_key)
        color_key_layout.addWidget(btn_pick_color)
        
        color_key_layout.addWidget(QLabel("Tolerance:"))
        self.slider_tolerance = QSlider(Qt.Orientation.Horizontal)
        self.slider_tolerance.setRange(0, 200)
        self.slider_tolerance.setValue(0) # 0 means disabled
        self.slider_tolerance.setFixedWidth(100)
        self.slider_tolerance.valueChanged.connect(self.on_detail_settings_changed)
        color_key_layout.addWidget(self.slider_tolerance) # Add to color_key_layout
        self.lbl_tol_val = QLabel("Off")
        color_key_layout.addWidget(self.lbl_tol_val) # Add to color_key_layout
        
        detail_settings_layout.addLayout(color_key_layout)
        
        # Add the Detail Group to Main Controls
        controls_layout.addLayout(detail_settings_layout)

        controls_layout.addStretch()
        layout.addLayout(controls_layout)

        self.detail_widget.setLayout(layout)
        self.stack.addWidget(self.detail_widget)
        
        self.current_detail_item = None

    def set_manual_tool(self, mode):
        # Untoggle others
        if mode == "restore":
            self.btn_erase.setChecked(False)
            self.lbl_detail_image.mode = "restore" if self.btn_restore.isChecked() else "none"
        elif mode == "erase":
            self.btn_restore.setChecked(False)
            self.lbl_detail_image.mode = "erase" if self.btn_erase.isChecked() else "none"
            
    def on_brush_size_changed(self):
        val = self.slider_brush.value()
        self.lbl_detail_image.brush_size = val
        self.lbl_brush_val.setText(f"{val}px")

    def on_manual_mask_changed(self, pil_mask):
        if not self.current_detail_item:
            return
        
        # pil_mask is already a PIL Image (RGB)
        
        # Save to settings
        settings = self.current_detail_item.data(Qt.ItemDataRole.UserRole + 1) or {}
        settings["manual_mask"] = pil_mask
        self.current_detail_item.setData(Qt.ItemDataRole.UserRole + 1, settings)
        
        # Trigger full update (re-process with mask to ensure clean result)
        self.update_detail_view()

    def pick_color_key(self):
        self.status_bar.showMessage("Click on the image to pick the background color...")
        
        # Disable manual tools if active
        self.btn_restore.setChecked(False)
        self.btn_erase.setChecked(False)
        self.set_manual_tool("none")
        
        # Enable Pick Mode
        self.lbl_detail_image.mode = "pick"
        self.lbl_detail_image.setCursor(Qt.CursorShape.CrossCursor)

    def on_color_picked(self, color_tuple):
        r, g, b = color_tuple
        
        # Reset Mode
        self.lbl_detail_image.mode = "none"
        self.lbl_detail_image.setCursor(Qt.CursorShape.ArrowCursor)
        self.status_bar.showMessage(f"Picked Color: RGB({r}, {g}, {b})", 3000)
        
        # Save color to settings
        if self.current_detail_item:
            settings = self.current_detail_item.data(Qt.ItemDataRole.UserRole + 1) or {}
            settings["color_key"] = (r, g, b)
            
            # Enable tolerance if it was off (default to some visible value)
            if self.slider_tolerance.value() == 0:
                 self.slider_tolerance.setValue(20) # Good starting point for soft threshold
            
            self.current_detail_item.setData(Qt.ItemDataRole.UserRole + 1, settings)
            self.update_detail_view()

    def on_detail_settings_changed(self):
        if not self.current_detail_item:
            return
            
        erosion = self.slider_erosion.value()
        tolerance = self.slider_tolerance.value()
        alpha_matting = self.cb_alpha_matting.isChecked()
        
        self.lbl_erosion_val.setText(str(erosion))
        self.lbl_tol_val.setText(str(tolerance) if tolerance > 0 else "Off")
        
        # Save settings
        settings = self.current_detail_item.data(Qt.ItemDataRole.UserRole + 1) or {}
        settings["erosion"] = erosion
        settings["tolerance"] = tolerance
        settings["alpha_matting"] = alpha_matting
        self.current_detail_item.setData(Qt.ItemDataRole.UserRole + 1, settings)
        
        # Trigger update (might lag if real-time, maybe debounce later?)
        graphics_item = self.current_detail_item.data(Qt.ItemDataRole.UserRole)
        # Update thumbnail but not strictly necessary to update list icon every drag, 
        # but useful for canvas preview.
        if graphics_item:
             self.update_thumbnail(graphics_item, is_new=False)

    def open_detail_editor(self, list_item):
        self.current_detail_item = list_item
        self.update_detail_view(refresh_controls=True)
        self.stack.setCurrentIndex(1)
        
    def update_detail_view(self, refresh_controls=True):
        if not self.current_detail_item:
            self.lbl_detail_image.clear()
            # Disable controls?
            return
            
        settings = self.current_detail_item.data(Qt.ItemDataRole.UserRole + 1) or {}
        use_ai = settings.get("use_ai", False)
        erosion = settings.get("erosion", 0)
        tolerance = settings.get("tolerance", 0)
        alpha_matting = settings.get("alpha_matting", False)
        manual_mask = settings.get("manual_mask", None)
        
        if refresh_controls:
            # Update Button Text
            self.btn_detail_ai.setChecked(use_ai)
            self.btn_detail_ai.setText(f"Magic BG Removal: {'ON' if use_ai else 'OFF'}")
            
            # Alpha Matting
            self.cb_alpha_matting.blockSignals(True)
            self.cb_alpha_matting.setChecked(alpha_matting)
            self.cb_alpha_matting.blockSignals(False)
            
            # Update Sliders (Block signals to avoid loops)
            self.slider_erosion.blockSignals(True)
            self.slider_erosion.setValue(erosion)
            self.slider_erosion.blockSignals(False)
            self.lbl_erosion_val.setText(str(erosion))
            
            self.slider_tolerance.blockSignals(True)
            self.slider_tolerance.setValue(tolerance)
            self.slider_tolerance.blockSignals(False)
            self.lbl_tol_val.setText(str(tolerance) if tolerance > 0 else "Off")
        
        if self.current_detail_item:
            # Get Image
            graphics_item = self.current_detail_item.data(Qt.ItemDataRole.UserRole)
            if graphics_item:
                # 1. Get Base Processed Image (Full Clean)
                # To do this correctly for DrawingLabel, we need:
                # A. The processed image (result of AI+Color)
                # B. The Original Crop
                
                # We need to access original crop. process_item_image returns result.
                # Let's retrieve original crop manually or ask process_item_image to return it?
                # Actually process_item_image calls processor.process_crop which returns result.
                # We can call processor.process_crop with 'remove_bg=False' to get original crop?
                
                # Let's get "Result with Mask applied" for display normally.
                result_img = self.process_item_image(graphics_item, thumbnail_mode=False)
                
                # For DrawingLabel, we also need the "Original Crop" to paint from.
                # And we need the "Mask" from settings (already loaded).
                
                # Get Original Crop
                # We can cheat: call process_item_image with use_ai=False, ...
                orig_crop = self.process_item_image(graphics_item, thumbnail_mode=False, use_ai_override=False, settings_override={"use_ai":False, "erosion":0, "tolerance":0, "manual_mask":None})
                
                if result_img and orig_crop:
                     qim_res = ImageQt.ImageQt(result_img)
                     pix_res = QPixmap.fromImage(qim_res)
                     
                     qim_orig = ImageQt.ImageQt(orig_crop)
                     pix_orig = QPixmap.fromImage(qim_orig)
                     
                     # Convert stored PIL mask to QImage if exists
                     # Wait, for DrawingLabel now we pass PIL Image directly!
                     # No need to convert to QImage
                     
                     self.lbl_detail_image.set_content(pix_res, pix_orig, manual_mask)
                else:
                     self.lbl_detail_image.setText("Error processing image")
                
                # Update thumbnail too
                self.update_thumbnail(graphics_item, is_new=False)

    def toggle_detail_ai(self):
        if not self.current_detail_item:
            return
            
        use_ai = self.btn_detail_ai.isChecked()
        
        # Update Settings
        settings = self.current_detail_item.data(Qt.ItemDataRole.UserRole + 1) or {}
        settings["use_ai"] = use_ai
        self.current_detail_item.setData(Qt.ItemDataRole.UserRole + 1, settings)
        
        # Update View
        self.update_detail_view(refresh_controls=True)
        
        # Update Thumbnail
        graphics_item = self.current_detail_item.data(Qt.ItemDataRole.UserRole)
        if graphics_item:
            self.update_thumbnail(graphics_item, is_new=False)

    def set_ai_for_selected(self, enable):
        selected_items = self.preview_list.selectedItems()
        if not selected_items:
             self.status_bar.showMessage("No items selected.", 3000)
             QMessageBox.information(self, "Info", "Please select items in the preview list first.")
             return

        action = "Enabling" if enable else "Disabling"
        self.status_bar.showMessage(f"{action} Magic BG Removal for {len(selected_items)} items...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        # QApplication.processEvents() # Remove processEvents to avoid recursion issues during undo command creation if any
        
        try:
            self.undo_stack.beginMacro(f"{action} BG Removal")
            count = 0
            for list_item in selected_items:
                 settings = list_item.data(Qt.ItemDataRole.UserRole + 1) or {}
                 old_val = settings.get("use_ai", False)
                 
                 # Optimization: Only push command if value actually changes OR if we want to force re-process
                 # User complained about "nothing happens", so we previously removed the check.
                 # But for Undo, if we don't change state, Undo does nothing.
                 # However, re-processing a "True" to "True" is just a refresh. 
                 # Undo of "True" -> "True" is "True". 
                 # So logic:
                 # If we want to support "Force Refresh", that's not really an undoable state change.
                 # But if the user clicks "ON", they expect it to be ON.
                 # If it was OFF, Undo makes it OFF.
                 # If it was ON, Undo makes it ON (no change).
                 
                 # The user wants "Undo to return to original status".
                 # So if it was OFF, Undo goes to OFF.
                 
                 cmd = PropertyChangeCommand(list_item, "use_ai", old_val, enable, self)
                 self.undo_stack.push(cmd)
                 count += 1
            self.undo_stack.endMacro()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An error occurred: {e}")
            self.status_bar.showMessage(f"Error: {e}")
        finally:
            QApplication.restoreOverrideCursor()
            self.status_bar.showMessage(f"Processed {count} items.", 3000)

    def on_model_combo_changed(self, text):
        # Map text to model name
        model_map = {
            "Standard (u2net)": "u2net",
            "General Use (isnet-general-use)": "isnet-general-use",
            "Anime (isnet-anime)": "isnet-anime"
        }
        model_name = model_map.get(text, "u2net")
        
        # Update settings for selected items
        selected_items = self.preview_list.selectedItems()
        if not selected_items:
            return

        self.undo_stack.beginMacro("Change AI Model")
        for list_item in selected_items:
            settings = list_item.data(Qt.ItemDataRole.UserRole + 1) or {}
            old_model = settings.get("model_name", "isnet-anime")
            
            if old_model != model_name:
                cmd = PropertyChangeCommand(list_item, "model_name", old_model, model_name, self)
                self.undo_stack.push(cmd)
                
        self.undo_stack.endMacro()



    def set_ai_for_all(self, enable):
        all_items = []
        for i in range(self.preview_list.count()):
            all_items.append(self.preview_list.item(i))
            
        if not all_items:
             self.status_bar.showMessage("No items to process.", 3000)
             return
             
        self._batch_set_ai(all_items, enable)

    def _batch_set_ai(self, items, enable):
        action = "Enabling" if enable else "Disabling"
        self.status_bar.showMessage(f"{action} Magic BG Removal for {len(items)} items...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        
        try:
            self.undo_stack.beginMacro(f"{action} BG Removal (Batch)")
            count = 0
            for list_item in items:
                 settings = list_item.data(Qt.ItemDataRole.UserRole + 1) or {}
                 old_val = settings.get("use_ai", False)
                 
                 # Only push if changed
                 if old_val != enable:
                     cmd = PropertyChangeCommand(list_item, "use_ai", old_val, enable, self)
                     self.undo_stack.push(cmd)
                     count += 1
            self.undo_stack.endMacro()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An error occurred: {e}")
            self.status_bar.showMessage(f"Error: {e}")
        finally:
            QApplication.restoreOverrideCursor()
            self.status_bar.showMessage(f"Processed {count} items.", 3000)

    def _create_toolbar(self):
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(toolbar)
        
        action_open = QAction("Open Image", self)
        action_open.triggered.connect(self.open_image)
        toolbar.addAction(action_open)
        
        toolbar.addSeparator()
        
        # Tools
        grp = QActionGroup(self)
        
        self.action_rect = QAction("Rectangle", self)
        self.action_rect.setCheckable(True)
        self.action_rect.setChecked(True)
        self.action_rect.triggered.connect(lambda: self.set_tool("rect"))
        grp.addAction(self.action_rect)
        toolbar.addAction(self.action_rect)
        
        self.action_lasso = QAction("Lasso", self)
        self.action_lasso.setCheckable(True)
        self.action_lasso.triggered.connect(lambda: self.set_tool("lasso"))
        grp.addAction(self.action_lasso)
        toolbar.addAction(self.action_lasso)
        
        toolbar.addSeparator()
        
        # Grid Tools
        action_grid2 = QAction("Grid 2x2", self)
        action_grid2.triggered.connect(lambda: self.generate_grid(2))
        toolbar.addAction(action_grid2)
        
        action_grid3 = QAction("Grid 3x3", self)
        action_grid3.triggered.connect(lambda: self.generate_grid(3))
        toolbar.addAction(action_grid3)

        toolbar.addSeparator()

        # Auto Detect
        action_auto = QAction("Auto Detect", self)
        action_auto.triggered.connect(self.auto_detect)
        toolbar.addAction(action_auto)
        
        toolbar.addSeparator()

        action_undo = QAction("Undo", self)
        action_undo.setShortcut(QKeySequence.StandardKey.Undo)
        action_undo.triggered.connect(self.undo_last_action)
        toolbar.addAction(action_undo)
        
        # Delete Action (Shortcut)
        action_delete = QAction("Delete", self)
        action_delete.setShortcut(QKeySequence.StandardKey.Delete)
        action_delete.triggered.connect(self.delete_selected_items)
        self.addAction(action_delete)
        # MacOS Backspace often triggers Delete
        action_backspace = QAction("Delete2", self)
        action_backspace.setShortcut(Qt.Key.Key_Backspace)
        action_backspace.triggered.connect(self.delete_selected_items)
        self.addAction(action_backspace)
        
        action_clear = QAction("Clear All", self)
        action_clear.triggered.connect(self.clear_selection)
        toolbar.addAction(action_clear)

    def set_tool(self, tool):
        self.scene.tool_mode = tool

    def undo_last_action(self):
        # ... logic ...
        pass

    def delete_selected_items(self):
        selected = self.scene.selectedItems()
        if not selected:
            return
            
        # Group delete into a macro?
        if len(selected) > 1:
            self.undo_stack.beginMacro("Delete Items")
            
        for item in selected:
            if isinstance(item, (ResizableRectItem, PolygonPathItem)):
                 cmd = RemoveItemCommand(self.scene, item, self.item_map, self.preview_list)
                 self.undo_stack.push(cmd)
                 
        if len(selected) > 1:
            self.undo_stack.endMacro()

    def undo_last_action(self):
        items = [i for i in self.scene.items() if isinstance(i, (ResizableRectItem, PolygonPathItem))]
        if items:
            item_to_remove = items[0] # Topmost
            # Remove from list
            list_item = self.item_map.get(item_to_remove)
            if list_item:
                row = self.preview_list.row(list_item)
                self.preview_list.takeItem(row)
                del self.item_map[item_to_remove]
            
            self.scene.removeItem(item_to_remove)

    def open_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if file_name:
            self.clear_selection()
            self.scene.clear()
            self.preview_list.clear() # Should already be cleared by clear_selection but just in case
            
            success, error = self.processor.load_image(file_name)
            if success:
                img = self.processor.original_image
                if img.mode == "RGB":
                    img = img.convert("RGBA")
                data = img.tobytes("raw", "RGBA")
                qimage = QImage(data, img.width, img.height, QImage.Format.Format_RGBA8888)
                pixmap = QPixmap.fromImage(qimage)
                
                self.image_item = self.scene.addPixmap(pixmap)
                self.scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())
            else:
                QMessageBox.critical(self, "Error", f"Failed to load image: {error}")

    def clear_selection(self):
        for item in list(self.item_map.keys()):
            self.scene.removeItem(item)
        self.item_map.clear()
        self.preview_list.clear()
        
    def generate_grid(self, partitions):
        if not self.image_item:
            return
            
        self.clear_selection()
        
        rect = self.scene.sceneRect()
        w = rect.width() / partitions
        h = rect.height() / partitions
        
        for i in range(partitions):
            for j in range(partitions):
                x = j * w
                y = i * h
                item = ResizableRectItem(QRectF(x, y, w, h))
                self.scene.addItem(item)
                self.on_item_added(item)

    def auto_detect(self):
        if not self.image_item:
            return
            
        self.clear_selection()
        
        boxes = self.processor.detect_objects()
        
        if not boxes:
            QMessageBox.information(self, "Info", "No distinct objects detected.")
            return
            
        for (x, y, w, h) in boxes:
            item = ResizableRectItem(QRectF(x, y, w, h))
            self.scene.addItem(item)
            self.on_item_added(item)

    # --- Sync Logic ---
    def on_item_added(self, item):
        self.update_thumbnail(item, is_new=True)

    def on_item_changed(self, item):
        self.update_thumbnail(item, is_new=False)

    def prepare_processing_args(self, item, thumbnail_mode=False, use_ai_override=None, target_size_override=None, settings_override=None):
        # Determine Settings
        settings = {}
        list_item = self.item_map.get(item)
        if list_item:
             stored_settings = list_item.data(Qt.ItemDataRole.UserRole + 1) or {}
             settings.update(stored_settings)
             
        if settings_override:
            settings.update(settings_override)

        # Get Params
        use_ai = settings.get("use_ai", False)
        if use_ai_override is not None:
             use_ai = use_ai_override
             
        erosion = settings.get("erosion", 0)
        tolerance = settings.get("tolerance", 0)
        alpha_matting = settings.get("alpha_matting", False)
        color_key = settings.get("color_key", None)
        if color_key is None:
            color_key = (255, 255, 255) # Default to white if not set
            
        manual_mask = settings.get("manual_mask", None)
        # If tolerance is 0, we pass None to processor
        tol_val = tolerance if tolerance > 0 else None
        
        model_name = settings.get("model_name", "u2net")
        
        args = {}

        if isinstance(item, ResizableRectItem):
            # Calculate Scene Coordinates (Image Coordinates)
            rect = item.rect()
            scene_pos = item.scenePos()
            x = int(rect.x() + scene_pos.x())
            y = int(rect.y() + scene_pos.y())
            w = int(rect.width())
            h = int(rect.height())
            
            target_size = target_size_override
            if target_size is None and thumbnail_mode:
                target_size = (150, 150) # Just for display

            args = {
                "crop_box": (x, y, w, h),
                "remove_bg": use_ai,
                "target_size": target_size,
                "auto_trim": False if thumbnail_mode else self.cb_trim.isChecked(),
                "erosion_size": erosion,
                "color_key_threshold": tol_val,
                "color_key_color": color_key,
                "manual_mask": manual_mask,
                "model_name": model_name,
                "alpha_matting": alpha_matting
            }
            
        elif isinstance(item, PolygonPathItem):
            pos = item.pos()
            abs_points = [(p[0] + pos.x(), p[1] + pos.y()) for p in item.original_points]
            
            target_size = target_size_override
            
            args = {
                "polygon_points": abs_points, 
                "remove_bg": use_ai, 
                "target_size": target_size, 
                "auto_trim": False if thumbnail_mode else self.cb_trim.isChecked(),
                "erosion_size": erosion,
                "color_key_threshold": tol_val,
                "color_key_color": color_key,
                "manual_mask": manual_mask,
                "model_name": model_name,
                "alpha_matting": alpha_matting
            }
            
        return args, settings

    def process_item_image(self, item, thumbnail_mode=False, use_ai_override=None, target_size_override=None, settings_override=None):
        args, _ = self.prepare_processing_args(item, thumbnail_mode, use_ai_override, target_size_override, settings_override)
        if not args:
            return None
        try:
            return self.processor.process_crop(**args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error in process_item_image: {e}")
            return None

    def update_thumbnail(self, item, is_new=False):
        try:
            # 1. Prepare Args (Main Thread)
            # We want Full Res for Canvas, effectively
            args, settings = self.prepare_processing_args(item, thumbnail_mode=False)
            if not args:
                return

            use_ai = args.get("remove_bg", False)
            
            # 2. Define Apply Function (runs on Main Thread after worker)
            def apply_result(processed_img):
                 # Update Canvas Preview (Full Res)
                 list_item = self.item_map.get(item)
                 
                 tolerance = settings.get("tolerance", 0)
                 manual_mask = settings.get("manual_mask", None)
                 show_preview = use_ai or (tolerance > 0) or (manual_mask is not None)
                 
                 if isinstance(item, ResizableRectItem):
                     if processed_img and show_preview:
                         qim = ImageQt.ImageQt(processed_img)
                         pix = QPixmap.fromImage(qim)
                         item.set_preview_image(pix)
                     else:
                         item.set_preview_image(QPixmap()) # Clear

                 if not processed_img:
                     return

                 # Scale for list (Thumbnail)
                 thumb_img = processed_img.copy()
                 thumb_img.thumbnail((100, 100))
                 qim = ImageQt.ImageQt(thumb_img)
                 pix = QPixmap.fromImage(qim)
                 icon = QIcon(pix)
                 
                 if is_new:
                      # New item
                      if item not in self.item_map: # Double check
                          list_item = QListWidgetItem(icon, f"Item {len(self.item_map) + 1}")
                          list_item.setData(Qt.ItemDataRole.UserRole, item)
                          
                          # Make checkable and checked by default
                          list_item.setFlags(list_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                          list_item.setCheckState(Qt.CheckState.Checked)
                          
                          self.preview_list.addItem(list_item)
                          self.item_map[item] = list_item
                          
                          # Store default settings if not compatible?
                          # Actually update_thumbnail reads settings first.
                          pass
                 else:
                      # Update existing
                      if list_item:
                          list_item.setIcon(icon)

            # 3. Execution
            if use_ai:
                # Async
                if hasattr(item, "start_scanning"):
                    item.start_scanning()
                    
                def worker_fn():
                    return self.processor.process_crop(**args)
                    
                def on_finished(result):
                    if hasattr(item, "stop_scanning"):
                        item.stop_scanning()
                    apply_result(result)
                    
                def on_error(err_msg):
                    if hasattr(item, "stop_scanning"):
                        item.stop_scanning()
                    print(f"Worker Error: {err_msg}")
                    
                worker = Worker(worker_fn)
                worker.signals.finished.connect(on_finished)
                worker.signals.error.connect(on_error)
                self.threadpool.start(worker)
                
            else:
                # Sync (Immediate)
                result = self.processor.process_crop(**args)
                apply_result(result)

        except Exception as e:
            print(f"Error processing thumbnail updates: {e}")
            import traceback
            traceback.print_exc()

    def on_list_item_clicked(self, list_item):
        # Select corresponding graphics item
        item = list_item.data(Qt.ItemDataRole.UserRole)
        if item:
            self.scene.clearSelection()
            item.setSelected(True)

    def show_context_menu(self, pos):
        item = self.preview_list.itemAt(pos)
        if not item:
            return
            
        menu = QMenu()
        
        # Check current AI status
        settings = item.data(Qt.ItemDataRole.UserRole + 1) or {}
        use_ai = settings.get("use_ai", False)
        
        action_toggle_ai = QAction(f"Magic BG Removal: {'ON' if use_ai else 'OFF'}", self)
        action_toggle_ai.triggered.connect(lambda: self.toggle_ai(item))
        menu.addAction(action_toggle_ai)
        
        action_delete = QAction("Delete Selection", self)
        action_delete.triggered.connect(lambda: self.delete_preview_item(item))
        menu.addAction(action_delete)
        
        menu.exec(self.preview_list.mapToGlobal(pos))

    def toggle_ai(self, list_item):
        settings = list_item.data(Qt.ItemDataRole.UserRole + 1) or {}
        settings["use_ai"] = not settings.get("use_ai", False)
        list_item.setData(Qt.ItemDataRole.UserRole + 1, settings)
        
        # Update thumbnail
        graphics_item = list_item.data(Qt.ItemDataRole.UserRole)
        if graphics_item:
            self.update_thumbnail(graphics_item, is_new=False)

    def delete_preview_item(self, list_item):
        graphics_item = list_item.data(Qt.ItemDataRole.UserRole)
        if graphics_item:
            self.scene.removeItem(graphics_item)
            del self.item_map[graphics_item]
        
        row = self.preview_list.row(list_item)
        self.preview_list.takeItem(row)

    def export_images(self):
        output_dir = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if not output_dir:
            return

        target_size = None
        if self.rb_main.isChecked(): target_size = (240, 240)
        elif self.rb_tab.isChecked(): target_size = (96, 74)
        elif self.rb_sticker.isChecked(): target_size = (370, 320)
        elif self.rb_anim.isChecked(): target_size = (320, 270)
        
        print(f"Exporting to {output_dir}, Size: {target_size}")
        
        count = 0
        total_items = self.preview_list.count()
        print(f"Total items in list: {total_items}")
        
        for i in range(total_items):
            list_item = self.preview_list.item(i)
            # Default check state might be unchecked? 
            # If user hasn't checked/unchecked anything, what is the state?
            # QListWidgetItem checkState is checked if set.
            # But we need to ensure items HAVE check state enabled.
            if list_item.checkState() == Qt.CheckState.Unchecked:
                print(f"Item {i} is unchecked, skipping.")
                continue
                
            graphics_item = list_item.data(Qt.ItemDataRole.UserRole)
            if not graphics_item: 
                print(f"Item {i} has no graphics item.")
                continue
            
            # Use specific settings
            settings = list_item.data(Qt.ItemDataRole.UserRole + 1) or {}
            use_ai = settings.get("use_ai", False)
            
            try:
                print(f"Processing item {i}...")
                # Process Full Size with Target Size override
                processed_img = self.process_item_image(
                    graphics_item, 
                    thumbnail_mode=False, 
                    use_ai_override=use_ai, 
                    target_size_override=target_size,
                    settings_override=settings
                )
                
                if processed_img:
                    filename = f"sticker_{count+1:02d}.png"
                    save_path = os.path.join(output_dir, filename)
                    processed_img.save(save_path, "PNG")
                    print(f"Saved to {save_path}")
                    count += 1
                else:
                    print(f"Item {i} processed_img is None")
            except Exception as e:
                print(f"Error exporting item {i}: {e}")
                import traceback
                traceback.print_exc()

        QMessageBox.information(self, "Done", f"Exported {count} images to {output_dir}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
